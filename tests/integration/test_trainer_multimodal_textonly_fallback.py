from __future__ import annotations

from typing import Any, Dict

import torch
from datasets import Dataset

import os
import pytest
from src.training.grpo_multimodal_trainer import MultiModalGRPOTrainer
from trl.trl.trainer.grpo_config import GRPOConfig


def build_tiny_dataset() -> Dataset:
    data = [{"prompt": "hello world"} for _ in range(2)]
    return Dataset.from_list(data)


def dummy_reward(prompts, completions, **kwargs):
    return [1.0 for _ in completions]


@pytest.mark.integration
def test_text_only_fallback(monkeypatch):
    if os.environ.get("RUN_INTEGRATION") != "1":
        pytest.skip("Set RUN_INTEGRATION=1 to run integration tests that may download models.")
    # Minimal model stub via torch.nn for shape-compat is not trivial; here we check trainer init
    # and rely on upstream TRL tests for full forward. This ensures our subclass doesn't break init.
    grpo_args = GRPOConfig(output_dir="/tmp/out")
    trainer = MultiModalGRPOTrainer(
        model="google/gemma-3-4b-it",
        reward_funcs=dummy_reward,
        args=grpo_args,
        train_dataset=build_tiny_dataset(),
        processing_class=None,  # will be loaded by trainer
    )
    assert trainer is not None


