# build_and_push_processed_dataset.py
import os, io, tempfile
from itertools import islice
from typing import Any, Dict, List

import fsspec
from PIL import Image
from datasets import load_dataset, Dataset, Features, Value, Sequence, Image as HFImage

REPO_ID = os.environ.get("HF_REPO_ID", "DLNorb/video-r1-processed-mini")
SOURCE = "Video-R1/Video-R1-data"
SPLIT = "train"
TAKE_N = 100         # 作る規模を調整
MAX_FRAMES = 10        # B 方式のスナップショット枚数
EXTRACT_FRAMES = True  # ← A: False（軽量マニフェスト） / B: True（画像保存）

def _uniform_indices(n, k):
    if n <= 0: return []
    if n <= k: return list(range(n))
    step = n / k
    return [int(i * step) for i in range(k)]

def _materialize_to_tempfile(path: str) -> str:
    with fsspec.open(path, "rb") as f:
        data = f.read()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(data); tmp.flush(); tmp.close()
    return tmp.name

def _extract_frames_any_path(path: str, max_frames: int = 8) -> List[Image.Image]:
    frames = []
    tmp = None
    try:
        real = path
        if path.startswith("zip://") or "::hf://" in path or path.startswith("hf://"):
            real = _materialize_to_tempfile(path); tmp = real
        try:
            import decord
            vr = decord.VideoReader(real)
            for i in _uniform_indices(len(vr), max_frames):
                arr = vr[i].asnumpy()
                frames.append(Image.fromarray(arr))
            if frames: return frames
        except Exception:
            pass
        try:
            import cv2
            cap = cv2.VideoCapture(real)
            if cap.isOpened():
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for i in _uniform_indices(total, max_frames):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                    ok, frame = cap.read()
                    if ok:
                        frames.append(Image.fromarray(frame[:, :, ::-1]))  # BGR->RGB
            cap.release()
        except Exception:
            pass
        return frames
    finally:
        if tmp and os.path.exists(tmp):
            try: os.unlink(tmp)
            except: pass

def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()

def build_processed_dataset() -> Dataset:
    # 注釈JSON（あなたが使っているファイル）を読む
    ann = load_dataset("json", data_files="Video-R1-COT-165k.json")["train"]
    def ann_key(ex):
        import os
        ex["video_key"] = os.path.basename(ex["path"])  # "video_xxxx.mp4"
        return ex
    ann = ann.map(ann_key)
    ann_by_key = {}
    for ex in ann:
        ann_by_key.setdefault(ex["video_key"], []).append(ex)

    # ソースの動画リストを streaming=True で列挙（decode=False）
    vid = load_dataset(SOURCE, split=SPLIT, streaming=True)
    from datasets import Video
    vid = vid.cast_column("video", Video(decode=False))

    def vid_key(ex):
        fp = ex["video"]["path"]  # zip://...::hf://...
        inner = fp.split("::", 1)[0]
        import os
        ex["video_key"] = os.path.basename(inner)
        ex["video_path"] = fp
        return ex

    vid = vid.map(vid_key)
    sample = list(islice(vid, TAKE_N))

    rows: List[Dict[str, Any]] = []
    for v in sample:
        matches = ann_by_key.get(v["video_key"], [])
        if not matches: continue
        a = matches[0]
        # ユーザ向けテキスト（文字列に統一）
        question = a.get("problem") or ""
        options = a.get("options") or []
        if options:
            opt_text = "\n".join(options)
            user_text = f"{question}\n\nOptions:\n{opt_text}\n\nAnswer with the best option letter (A/B/C/D)."
        else:
            user_text = f"{question}\n\nAnswer concisely."

        if EXTRACT_FRAMES:
            frames = _extract_frames_any_path(v["video_path"], max_frames=MAX_FRAMES) or []
            frames_bytes = [_pil_to_png_bytes(im) for im in frames]  # list[bytes]
        else:
            frames_bytes = []  # マニフェスト方式では保存しない

        rows.append({
            "prompt": user_text,
            "video_path": v["video_path"],   # A/B どちらにも残すと便利
            "frames_bytes": frames_bytes,                # A: [], B: list[bytes]
            "metadata": {
                "problem_id": a.get("problem_id"),
                "problem_type": a.get("problem_type"),
                "data_source": a.get("data_source"),
                "solution": a.get("solution"),
                "video_key": v["video_key"],
            },
        })

    # Features を固定して Arrow の型を安定化
    if EXTRACT_FRAMES:
        feats = Features({
            "prompt": Value("string"),
            "video_path": Value("string"),
            "frames_bytes": Sequence(Value("binary")),     # list<binary>
            "metadata": {"problem_id": Value("int64"), "problem_type": Value("string"),
                         "data_source": Value("string"), "solution": Value("string"),
                         "video_key": Value("string")},
        })
    else:
        feats = Features({
            "prompt": Value("string"),
            "video_path": Value("string"),
            "frames_bytes": Sequence(Value("binary")),     # 空でも型を固定
            "metadata": {"problem_id": Value("int64"), "problem_type": Value("string"),
                         "data_source": Value("string"), "solution": Value("string"),
                         "video_key": Value("string")},
        })

    ds = Dataset.from_list(rows, features=feats)
    return ds

if __name__ == "__main__":
    ds = build_processed_dataset()
    # 分割が大きい場合は自動でシャーディングされます
    ds.push_to_hub(REPO_ID, private=True, max_shard_size="2GB")
    print("Pushed to", REPO_ID)
