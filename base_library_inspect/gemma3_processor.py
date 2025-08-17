# gemma3_processor_image_input_debug.py
# ---- 使い方 ----
#   python gemma3_processor_image_input_debug.py --processor google/gemma-3-4b-it
#   もしくは環境に合わせて --processor を変更してください。
#
# 何をするか:
#   - ダミー画像を作る（PIL / numpy / torch）
#   - Single / List / List-of-List 形式を網羅
#   - テキスト引数（str / list[str]）の組み合わせを網羅
#   - return_tensors / padding の有無を切り替えて呼び出し
#   - 成功/失敗と、出力dictのキー・テンソルshapeを表示

import argparse
import traceback
import numpy as np

from PIL import Image
import torch

from transformers import AutoProcessor
from typing import Any, Dict, List, Tuple, Union

def make_dummy_pil(w=224, h=224):
    arr = (np.random.rand(h, w, 3) * 255).astype("uint8")
    return Image.fromarray(arr)

def make_dummy_np(w=224, h=224):
    # [H, W, C]
    return (np.random.rand(h, w, 3) * 255).astype("uint8")

def make_dummy_torch(w=224, h=224):
    # [C, H, W]
    return (torch.rand(3, h, w) * 255).to(torch.uint8)

def summarize_output(tag: str, output: Dict[str, Any]):
    print(f"  [{tag}] keys: {list(output.keys())}")
    for k, v in output.items():
        try:
            if isinstance(v, torch.Tensor):
                print(f"    - {k}: torch.Tensor shape={tuple(v.shape)} dtype={v.dtype}")
            elif isinstance(v, list) and len(v) and isinstance(v[0], torch.Tensor):
                shapes = [tuple(t.shape) for t in v]
                print(f"    - {k}: list[torch.Tensor] shapes={shapes}")
            elif isinstance(v, list) and len(v) and isinstance(v[0], (list, tuple)):
                ln = [len(x) for x in v]
                print(f"    - {k}: nested list lengths={ln}")
            else:
                # fallback – keep it short
                s = str(type(v))
                if hasattr(v, "shape"):
                    s += f" shape={getattr(v, 'shape', None)}"
                print(f"    - {k}: {s}")
        except Exception as e:
            print(f"    - {k}: (could not summarize) {e}")

def try_case(
    title: str,
    processor: AutoProcessor,
    images: Union[Any, List[Any], List[List[Any]]],
    text: Union[str, List[str]],
    return_tensors: Union[None, str] = None,
    padding: Union[bool, str, None] = None,
    max_images: Union[int, None] = None,
):
    print("\n" + "=" * 88)
    print(f"CASE: {title}")
    print(f"  images type summary: {type(images)}")
    if isinstance(images, list) and len(images) and isinstance(images[0], list):
        print(f"  (batch size: {len(images)} | inner lengths: {[len(x) for x in images]})")
    elif isinstance(images, list):
        print(f"  (list length: {len(images)})")
    else:
        print("  (single image)")

    print(f"  text: {text if isinstance(text, str) else f'list(len={len(text)})'}")
    print(f"  return_tensors: {return_tensors} | padding: {padding} | max_images: {max_images}")

    kwargs = {}
    if return_tensors is not None:
        kwargs["return_tensors"] = return_tensors
    if padding is not None:
        kwargs["padding"] = padding
    # 一部実装では max_images のような引数がある場合があるので、存在すれば渡す
    if max_images is not None:
        kwargs["max_images"] = max_images

    try:
        out = processor(images=images, text=text, **kwargs)
        print("  -> SUCCESS")
        summarize_output("processor_output", out)
    except Exception:
        print("  -> ERROR")
        traceback.print_exc(limit=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processor", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--w", type=int, default=256)
    parser.add_argument("--h", type=int, default=256)
    args = parser.parse_args()

    print(f"Loading processor: {args.processor}")
    processor = AutoProcessor.from_pretrained(args.processor)
    processor = processor.image_processor
    # ---- ダミー画像作成 ----
    pil1 = make_dummy_pil(args.w, args.h)
    pil2 = make_dummy_pil(args.w, args.h)
    pil3 = make_dummy_pil(args.w, args.h)

    np1 = make_dummy_np(args.w, args.h)
    np2 = make_dummy_np(args.w, args.h)

    t1 = make_dummy_torch(args.w, args.h)
    t2 = make_dummy_torch(args.w, args.h)

    # ---- テストケース群 ----
    # A. Single image（PIL）
    try_case(
        "A: single PIL image + text(str)",
        processor,
        images=pil1,
        text="Describe this image.",
        return_tensors="pt",
    )

    # B. List[image]（同一サンプルに複数画像扱い）
    try_case(
        "B: list of PIL images (multi-image single sample) + text(str)",
        processor,
        images=[pil1, pil2],
        text="Compare these two images.",
        return_tensors="pt",
    )

    # C. List[List[image]]（バッチ：1サンプルのみ）
    try_case(
        "C: list of list PIL images (batch size 1) + text(list[str])",
        processor,
        images=[[pil1, pil2]],
        text=["What is common?"],
        return_tensors="pt",
    )

    # D. List[List[image]]（バッチ：2サンプル、内側の長さが同じ）
    try_case(
        "D: batch(2 samples) each with 2 images + text(list[str])",
        processor,
        images=[[pil1, pil2], [pil2, pil3]],
        text=["pair A", "pair B"],
        return_tensors="pt",
        padding=True,  # 念のため
    )

    # E. List[List[image]]（バッチ：2サンプル、内側の長さが違う＝ラギッド）
    #    → 実装によってはここで失敗する（パディングが無い/未対応）ことが多い
    try_case(
        "E: batch with ragged inner lists + text(list[str])",
        processor,
        images=[[pil1], [pil2, pil3]],
        text=["one image", "two images"],
        return_tensors="pt",
        padding=True,  # 効かない実装もあるため要確認
    )

    # F. single numpy image
    try_case(
        "F: single numpy image + text(str)",
        processor,
        images=np1,
        text="numpy image",
        return_tensors="pt",
    )

    # G. list of numpy images
    try_case(
        "G: list of numpy images + text(str)",
        processor,
        images=[np1, np2],
        text="two numpy images",
        return_tensors="pt",
    )

    # H. list of list torch tensors（明示的な [C,H,W]）
    #    内部で自動正規化される前提。実装により uint8→float 変換要求あり。
    try_case(
        "H: list of list torch tensors (batch size 1) + text(list[str])",
        processor,
        images=[[t1, t2]],
        text=["torch tensors"],
        return_tensors="pt",
        padding=True,
    )

    # I. single sample multi-image だが text を list[str] にする（APIの取り回し確認）
    try_case(
        "I: list of PIL images (single sample) + text(list[str])",
        processor,
        images=[pil1, pil2, pil3],
        text=["three images in one sample"],
        return_tensors="pt",
    )

    # J. batch=2 samples, multi-image 各長さ同じ + text=str（単一文字列で放り込む）
    #    → 実装によっては text がバッチにブロードキャストされる or エラー
    try_case(
        "J: batch(2 samples, 2 images each) + text(str)",
        processor,
        images=[[pil1, pil2], [pil2, pil3]],
        text="broadcast text?",
        return_tensors="pt",
        padding=True,
    )

    print("\nAll cases executed.")

if __name__ == "__main__":
    main()
