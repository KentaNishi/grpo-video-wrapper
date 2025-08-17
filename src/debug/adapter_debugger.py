# debug/mm_debug.py
from io import BytesIO
from typing import Any, List, Tuple, Union
import itertools
import re
import sys
import traceback

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from pathlib import Path

# ---- ユーティリティ ---------------------------------------------------------
def _is_image_like(x: Any) -> bool:
    if isinstance(x, Image.Image):
        return True
    if isinstance(x, np.ndarray):
        return x.ndim in (3, 4)  # (H,W,C) or (B,H,W,C)
    if torch.is_tensor(x):
        return x.ndim in (3, 4)  # (C,H,W) or (B,C,H,W)
    return False

def _summarize_bad_items(images_batch: Any) -> List[Tuple[Any, Any, str]]:
    bad = []
    if isinstance(images_batch, (list, tuple)):
        if images_batch and isinstance(images_batch[0], (list, tuple)):
            for i, sample in enumerate(images_batch):
                if not isinstance(sample, (list, tuple)):
                    bad.append(((i,), type(sample), "inner-not-list"))
                    continue
                if len(sample) == 0:
                    bad.append(((i,), None, "empty-inner"))
                for j, im in enumerate(sample):
                    if not _is_image_like(im):
                        bad.append(((i, j), type(im), "not-image-like"))
        else:
            for j, im in enumerate(images_batch):
                if not _is_image_like(im):
                    bad.append(((j,), type(im), "not-image-like"))
    else:
        if not _is_image_like(images_batch):
            bad.append((("single",), type(images_batch), "not-image-like"))
    return bad

def _normalize_images(images_batch: Any):
    """(flat_images, counts_per_sample) を返す"""
    if isinstance(images_batch, (list, tuple)):
        if images_batch and isinstance(images_batch[0], (list, tuple)):
            counts = [len(s) for s in images_batch]
            flat = list(itertools.chain.from_iterable(images_batch))
            return flat, torch.tensor(counts, dtype=torch.long)
        else:
            return list(images_batch), torch.tensor([len(images_batch)], dtype=torch.long)
    else:
        return [images_batch], torch.tensor([1], dtype=torch.long)

def _soft_token_count(s: str) -> int:
    return len(re.findall(r"<image_soft_token>", s))

def _check_prompt_image_alignment(prompts_text: Any, image_counts: torch.Tensor):
    if isinstance(prompts_text, str):
        prompts = [prompts_text]
    else:
        prompts = list(prompts_text)

    ok = True
    msgs = []
    if len(prompts) != len(image_counts):
        ok = False
        msgs.append(f"len(prompts)={len(prompts)} != batch={len(image_counts)}")

    for i, (p, nimg) in enumerate(zip(prompts, image_counts.tolist())):
        st = _soft_token_count(p) if isinstance(p, str) else 0
        # 0 か 画像枚数一致を推奨（テンプレート仕様に合わせて調整可）
        if st not in (0, nimg):
            ok = False
            msgs.append(f"sample {i}: image_soft_token={st} but images={nimg}")
    return ok, msgs, prompts

# ---- 外部から呼ぶラッパ -----------------------------------------------------
def run_mm_adapter_with_debug(
    mm_adapter,
    prompts_text,
    images_batch,
    *,
    return_tensors: str = "pt",
    padding: bool | str = True,
    strict_align: bool = False,   # TrueならアラインNGで例外にする
    log_prefix: str = "DEBUG mm_adapter"
):
    print("\n" + "=" * 96)
    print(f"{log_prefix} (external)")

    # 入力チェック
    bad = _summarize_bad_items(images_batch)
    if bad:
        print("\033[31m[INPUT]\033[0m invalid image items detected (showing up to 10):")
        for where, typ, why in bad[:10]:
            print(f"  - at {where}: {typ} ({why})")

    flat_images, image_counts = _normalize_images(images_batch)
    total_images = int(image_counts.sum().item())
    print(f"images: batch={len(image_counts)} | per-sample={image_counts.tolist()} | total={total_images}")

    ok_align, msgs, prompts_norm = _check_prompt_image_alignment(prompts_text, image_counts)
    for m in msgs:
        print(("\033[31m[ALIGN]\033[0m " if "!=" in m or "but" in m else "\033[33m[ALIGN]\033[0m ") + m)
    if strict_align and not ok_align:
        raise ValueError("Prompt/Image alignment error: " + " | ".join(msgs))

    # まず元の形で試す（実装がlist-of-list対応していれば通る）
    try:
        out = mm_adapter(
            text=prompts_text,
            images=images_batch,
            return_tensors=return_tensors,
            padding=padding,
        )
        print("\033[32m[OK]\033[0m mm_adapter accepted original structure.")
        return out
    except Exception as e:
        print("\033[31m[EXCEPTION]\033[0m original-call:", e)
        traceback.print_exc(limit=2, file=sys.stdout)

    # 失敗したらフラット化ワークアラウンド
    print("[RETRY] trying flattened images with prompts aligned …")
    try:
        out = mm_adapter(
            text=prompts_norm,
            images=flat_images,
            return_tensors=return_tensors,
            padding=padding,
        )
        # 後段（model.forward）で必要になるので保持
        if "num_crops" not in out:
            out["num_crops"] = image_counts
        print("\033[33m[WORKAROUND]\033[0m flattened path succeeded. "
              f"pv={tuple(getattr(out.get('pixel_values', None), 'shape', []))} "
              f"num_crops={image_counts.tolist()}")
        return out
    except Exception as e2:
        print("\033[31m[EXCEPTION-RETRY]\033[0m flattened-call:", e2)
        traceback.print_exc(limit=2, file=sys.stdout)

    # さらに単一サンプルだけで切り分け
    try:
        if isinstance(images_batch, (list, tuple)) and images_batch and isinstance(images_batch[0], (list, tuple)):
            print("[RETRY] single-sample test …")
            out = mm_adapter(
                text=prompts_norm[:1],
                images=images_batch[0],
                return_tensors=return_tensors,
                padding=padding,
            )
            print("\033[33m[WORKAROUND]\033[0m single-sample path succeeded.")
            return out
    except Exception as e3:
        print("\033[31m[EXCEPTION-SINGLE]\033[0m single-sample:", e3)
        traceback.print_exc(limit=2, file=sys.stdout)

    raise RuntimeError("mm_adapter failed for all tried paths (original/flat/single).")


def _to_pil_from_bytes(data: bytes) -> Image.Image:
    with BytesIO(data) as bio:
        img = Image.open(bio)
        img.load()  # ensure fully loaded
        return img

def _to_pil_from_ndarray(arr: np.ndarray) -> Image.Image:
    # (H, W, C) or (H, W)
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)  # gray→RGB
    elif arr.ndim != 3:
        raise ValueError(f"Unsupported ndarray ndim={arr.ndim}")
    if arr.dtype != np.uint8:
        # [0,1] float 等を uint8 へ
        arr = np.clip(arr, 0, 1) if np.issubdtype(arr.dtype, np.floating) else arr
        arr = (arr * 255).astype(np.uint8) if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.uint8)
    return Image.fromarray(arr)

def _to_pil_from_tensor(t: torch.Tensor) -> Image.Image:
    # [C,H,W] or [H,W,C]
    if t.ndim == 2:
        t = t.unsqueeze(0).repeat(3, 1, 1)  # gray→3ch
    if t.ndim != 3:
        raise ValueError(f"Unsupported tensor ndim={t.ndim}")
    if t.shape[0] in (1,3):  # CHW
        chw = t
        chw = chw.to(dtype=torch.uint8) if chw.dtype != torch.uint8 else chw
        arr = chw.permute(1,2,0).cpu().numpy()
    elif t.shape[-1] in (1,3):  # HWC
        hwc = t
        hwc = hwc.to(dtype=torch.uint8) if hwc.dtype != torch.uint8 else hwc
        arr = hwc.cpu().numpy()
    else:
        raise ValueError(f"Unsupported channels in tensor shape={tuple(t.shape)}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return Image.fromarray(arr)

def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img

def sanitize_images_batch(
    images_batch: Any,
    *,
    strict: bool = True,
    allow_paths: bool = True,
    log_prefix: str = "SANITIZE"
):
    """
    任意の single / list / list-of-list 構造を保ったまま、
    各要素を PIL.Image(RGB) に正規化する。
    - bytes -> PIL
    - numpy.ndarray -> PIL
    - torch.Tensor -> PIL
    - pathlib.Path/str -> Image.open
    失敗要素があれば strict=True で例外、False ならそのまま残す（非推奨）。
    """
    def _convert_one(x):
        try:
            if isinstance(x, Image.Image):
                return _ensure_rgb(x)
            if isinstance(x, (bytes, bytearray, memoryview)):
                return _ensure_rgb(_to_pil_from_bytes(bytes(x)))
            if isinstance(x, np.ndarray):
                return _ensure_rgb(_to_pil_from_ndarray(x))
            if torch.is_tensor(x):
                return _ensure_rgb(_to_pil_from_tensor(x))
            if allow_paths and (isinstance(x, (str, Path)) and Path(x).exists()):
                with Image.open(x) as im:
                    im = im.convert("RGB")
                return im
            # ここまで来たら未対応
            if strict:
                raise TypeError(f"Unsupported image item type: {type(x)}")
            return x
        except UnidentifiedImageError as e:
            raise TypeError(f"Corrupted image bytes / cannot decode: {e}") from e

    def _walk(obj):
        if isinstance(obj, (list, tuple)):
            return [ _walk(o) for o in obj ]
        else:
            return _convert_one(obj)

    sanitized = _walk(images_batch)

    # 一応、元の構造と同じか軽くチェック（長さ）
    def _lengths(o):
        if isinstance(o, (list, tuple)):
            if len(o) and isinstance(o[0], (list, tuple)):
                return [len(x) for x in o]
            return len(o)
        return 1

    print(f"{log_prefix}: sanitized lengths={_lengths(sanitized)}")
    return sanitized