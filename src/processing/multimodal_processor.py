from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature


class MessagesCapableMultiModalProcessor(ProcessorMixin):
    """
    Adapter that wraps a transformers Processor/Tokenizer and exposes a messages-capable
    interface that accepts either text or messages along with lists of images and videos.
    The underlying `processing_class` must expose a `__call__` that accepts text or
    messages depending on model family.
    """
    attributes: List[str] = []
    optional_attributes: List[str] = []
    def __init__(self, processing_class: ProcessorMixin, config: Dict[str, Any]) -> None:
        # ★ ProcessorMixin の初期化（attributes などの内部状態を持つため必須）
        super().__init__()
        self._processing_class = processing_class
        self.config = config or {}

        # ★ 実体側の attributes をコピー（無ければ存在するものだけ推定）
        base_attrs = getattr(processing_class, "attributes", None)
        if base_attrs is not None:
            self.attributes = list(base_attrs)
        else:
            # よくある候補から存在チェック
            candidates = ["tokenizer", "image_processor", "feature_extractor"]
            self.attributes = [n for n in candidates if hasattr(processing_class, n)]

        # メタ情報も可能なら合わせる（任意）
        for meta in ("_auto_map", "image_processor_class", "tokenizer_class", "processor_class"):
            if hasattr(processing_class, meta):
                setattr(self, meta, getattr(processing_class, meta))

    def _prepare_inputs(
        self,
        text: Optional[List[str]],
        messages: Optional[List[List[Dict[str, Any]]]],
        images: Optional[List[List[Any]]],
        videos: Optional[List[List[Any]]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # Normalize prompt input: prefer messages when provided
        call_kwargs: Dict[str, Any] = {}
        if messages is not None:
            call_kwargs["messages"] = messages
        elif text is not None:
            call_kwargs["text"] = text
        else:
            raise ValueError("Either text or messages must be provided")

        # Normalize visual inputs: videos flattened to frames treated as visual items
        # 下流 Processor が未対応ならキーが無いだけで無視される想定
        if images is not None:
            call_kwargs["images"] = images
        if videos is not None:
            call_kwargs["videos"] = videos

        # Common processor options
        call_kwargs.update(dict(return_tensors="pt", padding=True))
        call_kwargs.update(kwargs)
        return call_kwargs

    def __call__(
        self,
        *,
        text: Optional[List[str]] = None,
        messages: Optional[List[List[Dict[str, Any]]]] = None,
        images: Optional[List[List[Any]]] = None,
        videos: Optional[List[List[Any]]] = None,
        return_mm_token_type_ids: Optional[bool] = True,
        **kwargs: Any,
    ) -> ProcessorOutput:
        call_kwargs = self._prepare_inputs(text, messages, images, videos, **kwargs)
        outputs = self._processing_class(**call_kwargs)

        # BatchFeature / dict 両対応で中身を触る
        data = outputs.data if hasattr(outputs, "data") else outputs

        # 画像メタ（なければ合成）。Trainer 側が参照するので必ず入れる。
        bsz = len(images) if images is not None else (len(messages) if messages is not None else len(text or []))
        if images is None:
            visual_items_per_sample = [0] * bsz
            image_grid_thw = [(0, 1, 1)] * bsz
            visual_item_lengths = [0] * bsz
        else:
            visual_items_per_sample = [len(imgs or []) for imgs in images]
            image_grid_thw = [(len(imgs or []), 1, 1) for imgs in images]
            visual_item_lengths = visual_items_per_sample  # 1画像=1アイテムとして扱う場合

        # 既に存在していれば尊重、無ければ補完
        if "visual_items_per_sample" not in data or data["visual_items_per_sample"] is None:
            data["visual_items_per_sample"] = visual_items_per_sample
        if "image_grid_thw" not in data or data["image_grid_thw"] is None:
            data["image_grid_thw"] = image_grid_thw
        if "visual_item_lengths" not in data or data["visual_item_lengths"] is None:
            data["visual_item_lengths"] = visual_item_lengths

        # tensor 化（BatchFeature でも dict でも OK）
        # 文字列/可変長はそのまま残るので安全
        def _maybe_tensorize(x):
            try:
                return torch.tensor(x)
            except Exception:
                return x

        for k in ("visual_items_per_sample", "visual_item_lengths"):
            if not torch.is_tensor(data[k]):
                data[k] = _maybe_tensorize(data[k])

        if not torch.is_tensor(data["image_grid_thw"]):
            # (B, 3) の long tensorへ
            try:
                data["image_grid_thw"] = torch.tensor(data["image_grid_thw"], dtype=torch.long)
            except Exception:
                pass

        # 変更を outputs に反映
        if hasattr(outputs, "update"):
            outputs.update(data)

        # transformers の Collator 互換に
        if hasattr(outputs, "convert_to_tensors"):
            outputs.convert_to_tensors("pt")

        print(f"outputs: {list(outputs.keys())}")
        return outputs

    # 保存系は実体へそのまま委譲（feature_extractor 無しでも落ちない）
    def save_pretrained(self, save_directory: str, **kwargs):
        return self._processing_class.save_pretrained(save_directory, **kwargs)

    def push_to_hub(self, *args, **kwargs):
        return self._processing_class.push_to_hub(*args, **kwargs)

    # それ以外の属性アクセスは包んだオブジェクトへ委譲
    def __getattr__(self, name):
        return getattr(self._processing_class, name)
