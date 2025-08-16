import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def logprob_consistency(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    pixel_values: Optional[torch.Tensor] = None,
    image_grid_thw: Optional[torch.Tensor] = None,
    pixel_attention_mask: Optional[torch.Tensor] = None,
    image_sizes: Optional[torch.Tensor] = None,
    logits_to_keep: int,
    temperature: float = 1.0,
    batch_size: Optional[int] = None,
) -> torch.Tensor:
    """
    動画あり vs. 動画無効化（pixel_attention_mask=0）で、生成済み completion トークンの平均ログ確率差を返す。
    スコアが高いほど、生成が動画に依存している（=整合性が高い）と解釈できる。

    returns: (B,) tensor
    """
    def _chunked_logps(
        disable_visual: bool,
    ) -> torch.Tensor:
        all_logps: list[torch.Tensor] = []
        B = input_ids.size(0)
        bsz = batch_size or B
        for s in range(0, B, bsz):
            e = s + bsz
            model_inputs = {
                "input_ids": input_ids[s:e],
                "attention_mask": attention_mask[s:e],
                "use_cache": False,
            }
            if pixel_values is not None:
                if image_grid_thw is not None:
                    model_inputs["image_grid_thw"] = image_grid_thw[s:e]
                    start_px = image_grid_thw[:s].prod(-1).sum().item()
                    end_px = image_grid_thw[:e].prod(-1).sum().item()
                    model_inputs["pixel_values"] = pixel_values[start_px:end_px]
                else:
                    model_inputs["pixel_values"] = pixel_values[s:e]
                if pixel_attention_mask is not None:
                    if disable_visual:
                        model_inputs["pixel_attention_mask"] = torch.zeros_like(pixel_attention_mask[s:e])
                    else:
                        model_inputs["pixel_attention_mask"] = pixel_attention_mask[s:e]
                if image_sizes is not None:
                    model_inputs["image_sizes"] = image_sizes[s:e]

            logits = model(**model_inputs).logits  # (b, L, V)
            # next-token用に右シフト: 末尾は除外
            logits = logits[:, :-1, :]
            # completion 部分のみを残す
            logits = logits[:, -logits_to_keep:, :] / temperature  # (b, T, V)

            target_ids = input_ids[s:e][:, -logits_to_keep:]  # (b, T)
            logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (b, T)

            # completion_mask で EOS 以降をマスク
            cmask = completion_mask[s:e].to(logp.dtype)
            # 長さが0になるのを避けるために分母に1e-8を加える
            mean_logp = (logp * cmask).sum(dim=1) / (cmask.sum(dim=1) + 1e-8)  # (b,)
            all_logps.append(mean_logp)
        return torch.cat(all_logps, dim=0)

    try:
        with_vis = _chunked_logps(disable_visual=False)
        without_vis = _chunked_logps(disable_visual=True)
        delta = with_vis - without_vis  # (B,)
    except Exception:
        # 一部のVLMは pixel_values が必須のため ablation に失敗する場合がある
        # その場合は NaN を返して上位で無視できるようにする
        B = input_ids.size(0)
        delta = torch.full((B,), float("nan"), device=input_ids.device)

    return delta


def visual_grad_consistency(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    pixel_values: Optional[torch.Tensor],
    image_grid_thw: Optional[torch.Tensor],
    pixel_attention_mask: Optional[torch.Tensor] = None,
    image_sizes: Optional[torch.Tensor] = None,
    logits_to_keep: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    生成済み completion トークンの対数尤度（負の合計NLL）に対する pixel_values の勾配ノルムを、サンプル毎に算出。
    値が大きいほど、モデルが視覚情報に依存して出力している（=整合性が高い）と解釈できる。
    returns: (B,) tensor
    """
    if pixel_values is None or image_grid_thw is None:
        return torch.full((input_ids.size(0),), float("nan"), device=input_ids.device)

    model.eval()
    device = input_ids.device

    # pixel_values をサンプル分割（image_grid_thw の T*H*W に従い連結されている前提）
    per_sample_counts = image_grid_thw.prod(-1)  # (B,)
    cum_counts = torch.cumsum(per_sample_counts, dim=0)  # (B,)
    starts = torch.cat([torch.zeros_like(cum_counts[:1]), cum_counts[:-1]], dim=0)  # (B,)
    starts = starts.tolist()
    ends = cum_counts.tolist()

    # 微分可能なコピー
    pixel_values_ = pixel_values.detach().clone().requires_grad_(True)

    def _pack_inputs() -> dict:
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        for i, (s, e) in enumerate(zip(starts, ends)):
            # サブテンソルの範囲が連続かつサンプル順に並んでいる前提でまとめて渡す
            pass
        model_inputs["image_grid_thw"] = image_grid_thw
        model_inputs["pixel_values"] = pixel_values_
        if pixel_attention_mask is not None:
            model_inputs["pixel_attention_mask"] = pixel_attention_mask
        if image_sizes is not None:
            model_inputs["image_sizes"] = image_sizes
        return model_inputs

    model_inputs = _pack_inputs()
    out = model(**model_inputs)
    logits = out.logits[:, :-1, :]  # (B, L-1, V)
    logits = logits[:, -logits_to_keep:, :] / temperature  # (B, T, V)
    target_ids = input_ids[:, -logits_to_keep:]  # (B, T)

    logp = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (B, T)
    cmask = completion_mask.to(logp.dtype)
    nll = -(logp * cmask).sum() / (cmask.sum() + 1e-8)

    # 勾配計算
    for p in model.parameters():
        if p.grad is not None:
            p.grad = None
    nll.backward()

    # サンプル毎に pixel_values の勾配ノルムを集計
    grad = pixel_values_.grad  # (sum_i N_i, C, H, W) など
    flat = grad.view(grad.size(0), -1)  # (sum_i N_i, D)
    scores = []
    for s, e in zip(starts, ends):
        if e <= s:
            scores.append(torch.tensor(float("nan"), device=device))
            continue
        g = flat[s:e]  # (N_i, D)
        # パッチ毎のL2→平均（スケール依存を弱めるため log を取る）
        val = g.norm(p=2, dim=1).mean()
        scores.append(torch.log(val + 1e-8))
    return torch.stack(scores, dim=0)