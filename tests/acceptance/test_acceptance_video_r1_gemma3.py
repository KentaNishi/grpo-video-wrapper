from __future__ import annotations

import os
import sys
import pytest


@pytest.mark.acceptance
def test_gemma3_video_r1_training_smoke(monkeypatch):
    """
    Acceptance smoke: use --dry-run to validate wiring without GPU.
    Enable with RUN_ACCEPTANCE=1 to avoid unexpected CI runs.
    """
    if os.environ.get("RUN_ACCEPTANCE") != "1":
        pytest.skip("Set RUN_ACCEPTANCE=1 to run acceptance smoke.")

    from cli import train_grpo_video

    argv = [
        "prog",
        "--model",
        "google/gemma-3-4b-it",
        "--dataset_source",
        "Video-R1/Video-R1-data",
        "--train_split",
        "train",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train_grpo_video.main()


