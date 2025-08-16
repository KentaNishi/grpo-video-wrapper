from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from itertools import islice

from datasets import Dataset, load_dataset, Video
from PIL import Image
import os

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

def _build_prompt_from_video_r1(record: Dict[str, Any], as_messages: bool = True) -> Any:
    question = record.get("problem") or ""
    options = record.get("options") or []
    # Build options block
    opt_text = "\n".join(options)
    user_text = f"{question}\n\nOptions:\n{opt_text}\n\nAnswer with the best option letter (A/B/C/D)."
    if as_messages:
        return [
            {"role": "system", "content": "You are a helpful, honest and concise assistant."},
            {"role": "user", "content": user_text},
        ]
    return user_text


def _uniform_frame_indices(num_frames: int, max_frames: int) -> List[int]:
    if num_frames <= 0:
        return []
    if num_frames <= max_frames:
        return list(range(num_frames))
    # uniform sampling
    step = num_frames / max_frames
    return [int(i * step) for i in range(max_frames)]


def _extract_frames(path: str, max_frames: int = 16) -> List[Image.Image]:
    """Extract up to max_frames frames uniformly from a video file path.
    Tries decord -> cv2 fallback. Returns PIL.Image frames.
    """
    frames: List[Image.Image] = []
    # Try decord
    try:
        import decord  # type: ignore

        vr = decord.VideoReader(path)
        idxs = _uniform_frame_indices(len(vr), max_frames)
        for i in idxs:
            frame = vr[i].asnumpy()
            frames.append(Image.fromarray(frame))
        return frames
    except Exception:
        pass

    # Try OpenCV
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return frames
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
        return frames
    except Exception:
        pass

    return frames


def _normalize_video_r1_record(
    record: Dict[str, Any],
    *,
    as_messages: bool = True,
    sample_video_frames: bool = True,
    max_frames: int = 16,
) -> Dict[str, Any]:
    prompt = _build_prompt_from_video_r1(record, as_messages=as_messages)
    video_path = record.get("path")
    videos: Optional[List[Any]] = None
    if sample_video_frames and isinstance(video_path, str):
        frames = _extract_frames(video_path, max_frames=max_frames)
        videos = frames
    else:
        videos = [video_path] if video_path is not None else None
    return {
        "prompt": prompt,
        "videos": videos,
        "metadata": {
            "problem_id": record.get("problem_id"),
            "problem_type": record.get("problem_type"),
            "data_source": record.get("data_source"),
            "solution": record.get("solution"),
        },
    }


def load_video_r1_dataset(
    source: str | None = None,
    split: str = "train",
    *,
    as_messages: bool = True,
    sample_video_frames: bool = True,
    max_frames: int = 16,
) -> Dataset:
    """
    Load Video-R1/Video-R1-datad and normalize to {prompt, videos, metadata}.

    Args:
        source: HF Hub dataset name or local json/jsonl directory. If None, tries a default.
        split: dataset split.
        as_messages: produce messages-format prompts when True, else plain text.
        sample_video_frames: when True, extract up to max_frames frames as videos list.
        max_frames: max frames to sample per video when sample_video_frames=True.
    """
    if source is None:
        # Default to official repo name provided by user
        source = "Video-R1/Video-R1-data"
    ann = load_dataset("json", data_files="/workspace/Video-R1-COT-165k.json")["train"]
    # 注釈のpathからファイル名だけ抽出
    def ann_key(ex):
        ex["video_key"] = os.path.basename(ex["path"])
        return ex

    ann = ann.map(ann_key)
    ann_by_key = {ex["video_key"]: ex for ex in ann}
    try:
        vid = load_dataset(source, split=split,streaming=True)
        vid = vid.cast_column("video", Video(decode=False))  # 先に無効化しておく
        def vid_key(ex):
            fullpath = ex["video"]["path"]
            # zip://.../xxx.mp4::hf://... → まず zip 内のファイル名だけ取る
            fname = os.path.basename(fullpath.split("::")[0])
            ex["video_key"] = fname
            return ex
        vid = vid.map(vid_key)
        vid_sample = list(islice(vid, 10))  # 先頭10件だけ
        joined = []
        for v in vid_sample:
            if v["video_key"] in ann_by_key:
                j = {**v, **ann_by_key[v["video_key"]]}
                joined.append(j)
        ds = Dataset.from_list(joined)
        print(ds[0])
    except Exception as e:
        raise RuntimeError(
            f"Failed to load dataset '{source}' split='{split}'. Provide a valid HF dataset name or local path. Original error: {e}"
        )

    def _map_fn(ex: Dict[str, Any]) -> Dict[str, Any]:
        return _normalize_video_r1_record(
            ex,
            as_messages=as_messages,
            sample_video_frames=sample_video_frames,
            max_frames=max_frames,
        )

    ds = ds.map(_map_fn, remove_columns=[c for c in ds.column_names if c not in ("prompt", "videos", "metadata")])
    return ds


