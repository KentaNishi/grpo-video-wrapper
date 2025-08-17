# src/data/collators.py
import io
from PIL import Image
import torch


def decode_frames_bytes_to_images(sample):
    """Datasetの 'videos': list[bytes] を list[PIL.Image] に復元"""
    vids = sample.get("frames_bytes", [])
    if isinstance(vids, list) and vids and isinstance(vids[0], (bytes, bytearray)):
        imgs = []
        for b in vids:
            try:
                imgs.append(Image.open(io.BytesIO(b)).convert("RGB"))
            except Exception:
                pass
        sample["images"] = imgs                 # Processorに渡す正式キー
    elif isinstance(vids, list) and not vids:
        sample["images"] = []                   # 空でもlistで
    return sample

def preprocess_samples(samples):
    """DataLoader から受け取った list-of-dicts を decode する共通処理"""
    fixed = []
    for s in samples:
        s = dict(s)
        s = decode_frames_bytes_to_images(s)
        fixed.append(s)
    return fixed   # list-of-dicts

def collate_for_grpo(samples):
    """GRPOTrainer が期待する list-of-dicts を返す"""
    return preprocess_samples(samples)


def collate_for_trainer(samples):
    """標準 Trainer が期待する dict-of-tensors を返す"""
    fixed = preprocess_samples(samples)
    batch = {}
    for k in fixed[0].keys():
        vals = [ex[k] for ex in fixed]
        # 画像リストなど tensor 化できないものはそのまま残す
        try:
            batch[k] = torch.tensor(vals)
        except Exception:
            batch[k] = vals
    return batch