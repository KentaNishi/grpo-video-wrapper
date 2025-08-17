from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from itertools import islice

from datasets import Dataset, load_dataset, Video
from PIL import Image
import os
import re
import fsspec
import tempfile
import io
from transformers import AutoTokenizer


@dataclass
class MultiModalSample:
    prompt: Any  # str or messages
    images: Optional[List[Any]] = None
    videos: Optional[List[Any]] = None
    media_positions: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

def keep_meta(ex):
    path = ex["video"]["path"] if isinstance(ex.get("video"), dict) else None
    ex = {k: v for k, v in ex.items() if k != "video"}
    ex["video_path"] = path
    return ex

def _resolve_special_tokens(tokenizer):
    """Tokenizer から special token の文字列表現を取得"""
    def id_to_str(idx):
        try:
            return tokenizer.convert_ids_to_tokens([idx])[0]
        except Exception:
            return tokenizer.decode([idx], skip_special_tokens=False)

    boi = getattr(tokenizer, "boi_token", None)
    eoi = getattr(tokenizer, "eoi_token", None)
    image_tok = getattr(tokenizer, "image_token", None)
    mm_tokens = getattr(tokenizer, "mm_tokens_per_image", 256)

    # idから変換
    if boi is None:
        boi_id = getattr(tokenizer, "boi_token_index", None)
        if boi_id is not None:
            boi = id_to_str(boi_id)
    if eoi is None:
        eoi_id = getattr(tokenizer, "eoi_token_index", None)
        if eoi_id is not None:
            eoi = id_to_str(eoi_id)
    if image_tok is None:
        img_id = getattr(tokenizer, "image_token_index", None)
        if img_id is not None:
            image_tok = id_to_str(img_id)

    return boi, image_tok, eoi, mm_tokens


def build_image_token_block(n_images: int, tokenizer) -> str:
    """画像n枚に対応する token ブロックを返す"""
    boi, image_tok, eoi, mm_tokens = _resolve_special_tokens(tokenizer)
    blocks = []
    print(boi, image_tok, eoi, mm_tokens)
    for _ in range(n_images):
        block = boi #+ " " + " ".join([image_tok] * mm_tokens) + " " + eoi
        blocks.append(block)
    return " ".join(blocks)


def _build_prompt_from_video_r1(record: Dict[str, Any], as_messages: bool = True) -> Any:
    question = record.get("problem") or ""
    options = record.get("options") or []
    problem_type = (record.get("problem_type") or "").lower()

    if options:
        opt_text = "\n".join(options)
        user_text = f"{question}\n\nOptions:\n{opt_text}\n\nAnswer with the best option letter (A/B/C/D)."
    else:
        # 数値/記述式など
        user_text = f"{question}\n\nAnswer concisely."
    
    if as_messages:
        return [
            {"role": "system", "content": "You are a helpful, honest and concise assistant."},
            {"role": "user", "content": user_text},
        ]
    return user_text

# ===================== Frame sampling utils =====================


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def _uniform_frame_indices(num_frames: int, max_frames: int) -> List[int]:
    if num_frames <= 0:
        return []
    if num_frames <= max_frames:
        return list(range(num_frames))
    # uniform sampling
    step = num_frames / max_frames
    return [int(i * step) for i in range(max_frames)]

def _is_fsspec_path(p: str) -> bool:
    # zip://...::hf://... などを検出
    return p.startswith("zip://") or "::hf://" in p or p.startswith("hf://")

def _materialize_to_tempfile(path: str) -> str:
    """
    fsspec対応パスをローカル一時ファイルに展開して、そのパスを返す。
    呼び出し側で unlink すること。
    """
    with fsspec.open(path, "rb") as f:
        data = f.read()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp.write(data)
        tmp.flush()
    finally:
        tmp.close()
    return tmp.name

def _extract_frames_any_path(path: str, max_frames: int = 16) -> List[Image.Image]:
    """
    zip://...::hf://... にも対応したフレーム抽出。
    decord → OpenCV の順でトライ。最後に一時ファイルを掃除。
    """
    temp_path = None
    real_path = path
    frames: List[Image.Image] = []

    try:
        if _is_fsspec_path(path):
            real_path = _materialize_to_tempfile(path)
            temp_path = real_path  # 後で削除

        # Try decord
        try:
            import decord  # type: ignore

            vr = decord.VideoReader(real_path)
            idxs = _uniform_frame_indices(len(vr), max_frames)
            for i in idxs:
                frame = vr[i].asnumpy()  # HWC, RGB
                frames.append(Image.fromarray(frame))
            if frames:
                return frames
        except Exception:
            pass

        # Try OpenCV
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(real_path)
            if cap.isOpened():
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                idxs = _uniform_frame_indices(total, max_frames)
                for i in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame))
                cap.release()
        except Exception:
            pass

        return frames
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass

# ===================== Record normalize =====================

def _normalize_video_r1_record(
    record: Dict[str, Any],
    *,
    as_messages: bool = False,
    sample_video_frames: bool = True,
    max_frames: int = 16,
    tokenizer: Any = AutoTokenizer.from_pretrained("google/gemma-3-4b-it"),
) -> Dict[str, Any]:
    prompt = _build_prompt_from_video_r1(record, as_messages=as_messages)

    # 優先順位: video_path（join時に付与） > record["video"]["path"]（streaming decode=False）
    # フォールバック: 注釈の path（ローカル相対のことが多い）
    video_path = (
        record.get("video_path")
        or (isinstance(record.get("video"), dict) and record["video"].get("path"))
        or record.get("path")
    )

    videos: Optional[List[Any]] = None
    if sample_video_frames and isinstance(video_path, str):
        frames = _extract_frames_any_path(video_path, max_frames=max_frames)
        videos = frames if frames else None
    else:
        videos = [video_path] if video_path is not None else None
    
    frames_bytes = [_pil_to_png_bytes(v) for v in videos]
    if isinstance(prompt, list):
        prompt_updated = []
        for p in prompt:
            if p.get("role") == "user":
                p["content"] = [{"type": "image"}]*len(videos) + [{"type": "text", "text": p["content"]}]
            prompt_updated.append(p)
        prompt = prompt_updated
    elif isinstance(prompt, str):
        img_tokens = build_image_token_block(len(videos), tokenizer) if len(videos) > 0 else ""
        prompt = img_tokens + prompt
        
    output_dict ={
        "prompt": prompt,
        "frames_bytes": frames_bytes,
        "metadata": {
            "problem_id": record.get("problem_id"),
            "problem_type": record.get("problem_type"),
            "data_source": record.get("data_source"),
            "solution": record.get("solution"),
            "video_key": record.get("video_key"),
            "video_path": video_path,
        },
    }    
    return output_dict

# ===================== Loader (streaming join) =====================

def load_video_r1_dataset(
    source: str | None = None,
    split: str = "train",
    *,
    as_messages: bool = False,
    sample_video_frames: bool = True,
    max_frames: int = 16,
    ann_json: str = "/work/grpo-video-wrapper/Video-R1-COT-165k.json",
    take_n: int = 10,
    filter_prefix: Optional[str] = None,   # 例: "CLEVRER" / "LLaVA-Video" など
    tokenizer: Any = AutoTokenizer.from_pretrained("google/gemma-3-4b-it"),
) -> Dataset:
    """
    Load Video-R1/Video-R1-data with streaming=True, join with annotation JSON,
    and normalize to {prompt, videos, metadata}.

    Args:
        source: HF Hub dataset name or local json/jsonl directory. If None, tries a default.
        split: dataset split.
        as_messages: produce messages-format prompts when True, else plain text.
        sample_video_frames: when True, extract up to max_frames frames as videos list.
        max_frames: max frames to sample per video when sample_video_frames=True.
        ann_json: path to annotation json file.
        take_n: number of samples to take from the dataset.
        filter_prefix: filter samples by prefix of the video_key.
    """
    if source is None:
        # Default to official repo name provided by user
        source = "Video-R1/Video-R1-data"
    try:
        ds = load_dataset("DLNorb/video-r1-processed-mini", split=split)
        def _add_image_token_block(ex):
            img_tokens = build_image_token_block(len(ex["frames_bytes"]), tokenizer) if len(ex["frames_bytes"]) > 0 else ""
            ex["prompt"] = img_tokens + ex["prompt"]
            return ex
        ds = ds.map(_add_image_token_block, remove_columns=[c for c in ds.column_names if c not in ("prompt", "frames_bytes", "metadata")])
        print(f"Loaded dataset from DLNorb/video-r1-processed-mini")
        return ds
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Loading from original dataset")

    # --- 注釈ロード & video_key 付与 ---
    ann = load_dataset("json", data_files=ann_json)["train"]

    def ann_key(ex):
        # 注釈の path: "./CLEVRER/train_videos/video_00006.mp4" → ベース名 or stem をキーに
        base = os.path.basename(ex["path"])
        ex["video_key"] = base  # 拡張子込みで突き合わせ（必要に応じて stem に変更）
        return ex

    ann = ann.map(ann_key)
    ann_by_key = {}
    for ex in ann:
        ann_by_key.setdefault(ex["video_key"], []).append(ex)

    # --- 動画リストを streaming で取得（decode=False） ---
    vid = load_dataset(source, split=split, streaming=True)
    vid = vid.cast_column("video", Video(decode=False))

    if filter_prefix:
        vid = vid.filter(lambda x: (x.get("data_source") or "").startswith(filter_prefix))

    def vid_key(ex):
        fullpath = ex["video"]["path"]  # "zip://.../train_videos/video_XXXX.mp4::hf://..."
        inner = fullpath.split("::", 1)[0]
        fname = os.path.basename(inner)  # "video_XXXX.mp4"
        ex["video_key"] = fname
        ex["video_path"] = fullpath      # 正しく参照できるよう残す
        return ex

    vid = vid.map(vid_key)

    # --- 少量だけ take して join ---
    vid_sample = list(islice(vid, take_n))
    joined = []
    for v in vid_sample:
        matches = ann_by_key.get(v["video_key"], [])
        if not matches:
            continue
        a = matches[0]  # 重複があれば最初のを採用（必要に応じてポリシー変更）
        joined.append({**v, **a})

    if not joined:
        raise RuntimeError("注釈と一致する動画が見つかりませんでした。filter_prefix やキー合わせを確認してください。")

    ds = Dataset.from_list(joined)

    # --- 正規化（プロンプト/フレーム抽出） ---
    def _map_fn(ex: Dict[str, Any]) -> Dict[str, Any]:
        return _normalize_video_r1_record(
            ex,
            as_messages=as_messages,
            sample_video_frames=sample_video_frames,
            max_frames=max_frames,
            tokenizer=tokenizer,
        )

    ds = ds.map(_map_fn, remove_columns=[c for c in ds.column_names if c not in ("prompt", "frames_bytes", "metadata")])
    return ds


