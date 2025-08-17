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

    def __init__(self, processing_class: ProcessorMixin, config: Dict[str, Any]) -> None:
        #super().__init__()
        self._processing_class = processing_class
        self.config = config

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
        if images is None and videos is None:
            pass
        else:
            call_kwargs["images"] = images
            call_kwargs["videos"] = videos

        # Common processor options
        call_kwargs.update(
            dict(
                return_tensors="pt",
                padding=True,
            )
        )
        call_kwargs.update(kwargs)
        return call_kwargs

    def __call__(
        self,
        *,
        text: Optional[List[str]] = None,
        messages: Optional[List[List[Dict[str, Any]]]] = None,
        images: Optional[List[List[Any]]] = None,
        videos: Optional[List[List[Any]]] = None,
        **kwargs: Any,
    ) -> BatchFeature:
        call_kwargs = self._prepare_inputs(text, messages, images, videos, **kwargs)
        outputs = self._processing_class(**call_kwargs)
        # Expect the underlying processor to provide the unified keys per spec
        visual_item_lengths = outputs.data.get("visual_item_lengths",[len(image_list) for image_list in images])
        visual_items_per_sample = outputs.get("visual_items_per_sample",[len(image_list) for image_list in images])
        image_grid_thw = outputs.get("image_grid_thw",[(len(image_list),1,1) for image_list in images])
        outputs.update({
            "visual_item_lengths":visual_item_lengths,
            "visual_items_per_sample":visual_items_per_sample,
            "image_grid_thw":image_grid_thw,
        }
        )
        outputs.convert_to_tensors("pt")
        print(f"outputs: {list(outputs.keys())}")
        return outputs
        
        
    # それ以外の属性アクセスは包んだオブジェクトへ委譲
    def __getattr__(self, name):
        # __getattr__ は見つからない属性だけに呼ばれる
        return getattr(self._processing_class, name)

