from __future__ import annotations

from typing import Any, Dict, List

import torch


class DummyProcessor:
    def __call__(self, **kwargs: Any) -> Dict[str, Any]:
        text = kwargs.get("text")
        messages = kwargs.get("messages")
        batch = len(text) if text is not None else len(messages)
        return {
            "input_ids": torch.ones(batch, 4, dtype=torch.long),
            "attention_mask": torch.ones(batch, 4, dtype=torch.long),
            "pixel_values": torch.randn(3, 224, 224),
            "visual_item_lengths": [1, 1, 1],
            "visual_items_per_sample": [1] * batch,
        }


def test_messages_input_supported():
    from src.processing.multimodal_processor import MessagesCapableMultiModalProcessor

    proc = MessagesCapableMultiModalProcessor(DummyProcessor(), config={})
    messages: List[List[Dict[str, Any]]] = [[{"role": "user", "content": "hi"}]]
    out = proc(messages=messages, images=[[None]], videos=[[]])
    assert out.input_ids.shape[0] == 1
    assert out.attention_mask.shape == out.input_ids.shape
    assert out.pixel_values is not None
    assert out.visual_item_lengths is not None


