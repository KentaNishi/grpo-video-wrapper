from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from transformers import GenerationConfig

from trl.trainer.grpo_trainer import GRPOTrainer
from trl.data_utils import maybe_apply_chat_template
from processing.multimodal_processor import MessagesCapableMultiModalProcessor
from training.consistency_metrics import logprob_consistency, visual_grad_consistency
from debug.adapter_debugger import run_mm_adapter_with_debug,sanitize_images_batch
import PIL
from transformers.feature_extraction_utils import BatchFeature
import torch.distributed as dist

def _move_to_device(obj, device):
    # 再帰的に Tensor を device へ。
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = type(obj)
        return t(_move_to_device(v, device) for v in obj)
    return obj

def _safe_gather_prompts(accel, data):
    """
    Returns a flat list of prompts on main process.
    On non-main processes returns [].
    Works whether accelerate exposes gather_object or not.
    """
    # 1) 新しい accelerate で gather_object があるならそれを使う
    if hasattr(accel, "gather_object"):
        gathered = accel.gather_object(data)
        return gathered if getattr(accel, "is_main_process", True) else []

    # 2) torch.distributed が使えるなら rank0 に集約
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        world_size = getattr(accel, "num_processes", dist.get_world_size())
        rank = getattr(accel, "process_index", dist.get_rank())
        dst = 0  # main process

        if rank == dst:
            recv_list = [None] * world_size
            dist.gather_object(data, object_gather_list=recv_list, dst=dst)
            flat = []
            for x in recv_list:
                if x:
                    # 各プロセスは list[dict|str|...] を渡している想定
                    flat.extend(x)
            return flat
        else:
            dist.gather_object(data, dst=dst)
            return []

    # 3) 単一プロセス/分散未初期化
    return data if getattr(accel, "is_main_process", True) else []

class MultiModalGRPOTrainer(GRPOTrainer):
    """
    GRPOTrainer extension that supports per-sample multiple images and videos (frame lists)
    and message-type prompts by directly calling a messages-capable processing_class.

    Notes:
    - Falls back to parent implementation when no visual inputs are present.
    - vLLM/paged paths are not overridden; if visual inputs exist, uses regular generate path.
    """
    def __init__(self, *args, data_collator=None, **kwargs):
        super().__init__(*args, **kwargs)  # 親は data_collator を受けない
        if data_collator is not None:
            self.data_collator = data_collator

    def _generate_and_score_completions(  # type: ignore[override]
        self, inputs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        has_images_key = any("images" in x for x in inputs)
        has_videos_key = any("videos" in x for x in inputs)
        has_image_key = any("image" in x for x in inputs)

        if not (has_images_key or has_videos_key) and not has_image_key:
            # Defer to parent for text-only
            return super()._generate_and_score_completions(inputs)

        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # Build prompts (string or messages)
        prompts = [x["prompt"] for x in inputs]
        original_prompts = [p if not isinstance(p, list) else [m.copy() for m in p] for p in prompts]

        # Collect visual inputs
        images_batch: Optional[List[List[Any]]] = None
        videos_batch: Optional[List[List[Any]]] = None

        if has_images_key:
            images_batch = [x.get("images") or [] for x in inputs]
        elif has_image_key:
            # Normalize single image -> list
            images_batch = [[x.get("image")] if x.get("image") is not None else [] for x in inputs]

        if has_videos_key:
            videos_batch = [x.get("videos") or [] for x in inputs]

        # If messages and we have images, insert image tokens into user content (prefix policy)
        is_conversational = isinstance(prompts[0], list)
        has_any_images = images_batch is not None and any(len(x) > 0 for x in images_batch)
        if is_conversational and has_any_images:
            for i, prompt in enumerate(prompts):
                num_images = len(images_batch[i]) if images_batch is not None else 0
                if num_images == 0:
                    continue
                for msg in prompt:
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("role") == "user":
                        content = msg.get("content")
                        if isinstance(content, str):
                            msg["content"] = ([{"type": "image"}] * num_images) + [
                                {"type": "text", "text": content}
                            ]
                        elif isinstance(content, list):
                            msg["content"] = ([{"type": "image"}] * num_images) + content
                        break
        # Apply chat template to messages to get text prompts for tokenizer
        if is_conversational:
            # Rebuild temporary examples list including modified prompts
            temp_inputs = [{**ex, "prompt": prompts[idx]} for idx, ex in enumerate(inputs)]
            prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in temp_inputs]
        else:
            prompts_text = prompts

        # If videos provided, flatten frames as additional images for processors that only accept images
        if videos_batch is not None:
            if images_batch is None:
                images_batch = [[] for _ in range(len(prompts))]
            for i, frames in enumerate(videos_batch):
                if frames:
                    if isinstance(frames[0], PIL.Image.Image):
                        images_batch[i].extend(frames)

        # Call messages-capable adapter with text + images (videos flattened above)
        mm_adapter = MessagesCapableMultiModalProcessor(self.processing_class, config={})
        proc_outputs = mm_adapter(
            text=prompts_text,
            images=images_batch,
            return_tensors="pt",
            padding=True,
        )
        # images_batch = sanitize_images_batch(images_batch, strict=True, log_prefix="GRPO SANITIZE")
        # proc_outputs = run_mm_adapter_with_debug(
        #         mm_adapter,
        #         prompts_text=prompts_text,
        #         images_batch=images_batch,
        #         return_tensors="pt",
        #         padding=True,
        #         strict_align=False,  # 必要なら True に
        # log_prefix="GRPO DEBUG"
        # )
        
        if isinstance(proc_outputs, BatchFeature):
            proc_inputs = {k: v for k, v in proc_outputs.data.items() if v is not None}
        else:
            proc_inputs = proc_outputs  # assume dict-like

        # If adapter provided visual_items_per_sample but not image_grid_thw, synthesize a grid for slicing
        if "visual_items_per_sample" in proc_inputs and "image_grid_thw" not in proc_inputs:
            counts = proc_inputs["visual_items_per_sample"]
            if isinstance(counts, list):
                image_grid_thw = torch.tensor([[max(c, 0), 1, 1] for c in counts], dtype=torch.long)
                proc_inputs["image_grid_thw"] = image_grid_thw
        # ★ ここでまとめて CUDA へ
        image_token_id = getattr(self.processing_class.tokenizer, "image_token_index", None)
        if image_token_id is None:
            image_token_id = self.processing_class.tokenizer.convert_tokens_to_ids(
                getattr(self.processing_class.tokenizer, "image_token", "<image_soft_token>")
            )
        #proc_inputs["input_ids"] = proc_inputs["input_ids"].masked_fill(proc_inputs["input_ids"] == image_token_id, 0)
        proc_inputs = _move_to_device(proc_inputs, self.accelerator.device)
        input_ids = proc_inputs['input_ids']
        num_image_tokens = (input_ids == image_token_id).sum().item()
        # 期待値 = 総画像枚数 × tokens_per_image
        tokens_per_image = getattr(self.processing_class.image_processor, "mm_tokens_per_image", 256)
        total_images = proc_inputs["pixel_values"].shape[0]  # ここは 20 のはず（2 * 10）
        expected = total_images * tokens_per_image

            f"(n_images={total_images}, tpi={tokens_per_image})")
        prompt_mask = proc_inputs['attention_mask']
        token_type_ids = proc_inputs['token_type_ids']
        pixel_values = proc_inputs['pixel_values']
        # Standard generation (align with parent GenerationConfig) or vLLM
        if self.use_vllm:
            # Use parent's vLLM path by delegating to super after preparing inputs
            # Fallback to parent's _generate_and_score_completions so that vLLM server/colocate is honored
            return super()._generate_and_score_completions(inputs)
        else:
            generation_config: GenerationConfig = self.generation_config
            with torch.no_grad():
                unwrapped_model = self.accelerator.unwrap_model(self.model_wrapped)
                unwrapped_model.generation_config = generation_config
                prompt_completion_ids = unwrapped_model.generate(
                    input_ids=input_ids,
                    attention_mask=prompt_mask,
                    token_type_ids=token_type_ids,
                    pixel_values=pixel_values,
                )
                

        prompt_length = input_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask after first EOS
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # For rewards: decode text completions as in parent
        completion_ids_list = [
            [t.item() for t, m in zip(row, mask_row) if m]
            for row, mask_row in zip(completion_ids, completion_mask)
        ]
        completion_lengths = completion_mask.sum(1)

        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()
            
            
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        batch_size = (
            self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
        )

        with torch.no_grad():
            # Importance sampling alignment
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self.args.gradient_accumulation_steps % generate_every != 0:
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    torch.cat([prompt_ids, completion_ids], dim=1),
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    pixel_values=pixel_values,
                    image_grid_thw=proc_inputs["image_grid_thw"],
                )
            else:
                old_per_token_logps = None

            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        torch.cat([prompt_ids, completion_ids], dim=1),
                        attention_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        pixel_values=pixel_values,
                        image_grid_thw=proc_inputs["image_grid_thw"],
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            self.model,
                            torch.cat([prompt_ids, completion_ids], dim=1),
                            attention_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            pixel_values=pixel_values,
                            image_grid_thw=proc_inputs["image_grid_thw"],
                        )
            else:
                ref_per_token_logps = None

        # completions and texts
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if isinstance(prompts[0], list):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        # --- Consistency metrics (video-text) ---
        if (pixel_values is not None) and (not self.use_vllm):
            full_input_ids = torch.cat([prompt_ids, completion_ids], dim=1)

            try:
                lp_delta = logprob_consistency(
                    self.accelerator.unwrap_model(self.model_wrapped),
                    input_ids=full_input_ids,
                    attention_mask=attention_mask,
                    completion_mask=completion_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=proc_inputs["image_grid_thw"],
                    logits_to_keep=logits_to_keep,
                    temperature=self.temperature,
                    batch_size=batch_size,
                )
                agg_lp_delta = self.accelerator.gather(lp_delta)
                self._metrics[mode]["consistency/logprob_delta_mean"].append(torch.nanmean(agg_lp_delta).item())
            except Exception:
                self._metrics[mode]["consistency/logprob_delta_mean"].append(float("nan"))

            try:
                with torch.enable_grad():
                    vg_score = visual_grad_consistency(
                        self.accelerator.unwrap_model(self.model_wrapped),
                        input_ids=full_input_ids,
                        attention_mask=attention_mask,
                        completion_mask=completion_mask,
                        pixel_values=pixel_values,
                        image_grid_thw=proc_inputs["image_grid_thw"],
                        logits_to_keep=logits_to_keep,
                        temperature=self.temperature,
                    )
                agg_vg = self.accelerator.gather(vg_score)
                self._metrics[mode]["consistency/visual_grad_norm_log_mean"].append(torch.nanmean(agg_vg).item())
            except Exception:
                self._metrics[mode]["consistency/visual_grad_norm_log_mean"].append(float("nan"))

        rewards_per_func = self._calculate_rewards(inputs, original_prompts, completions, completion_ids_list)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()
        advantages = advantages[process_slice]

        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())

        self._logs["prompt"].extend(_safe_gather_prompts(self.accelerator, prompts))
        self._logs["completion"].extend(_safe_gather_prompts(self.accelerator, completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        if pixel_values is not None:
            output["pixel_values"] = pixel_values
        if proc_inputs["image_grid_thw"] is not None:
            output["image_grid_thw"] = proc_inputs["image_grid_thw"]

        return output


