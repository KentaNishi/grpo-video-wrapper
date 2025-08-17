from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset
from transformers import AutoProcessor
from processing.multimodal_processor import MessagesCapableMultiModalProcessor

from specs.spec_manager import SpecificationManager
from training.grpo_multimodal_trainer import MultiModalGRPOTrainer
from data.video_r1_dataset import load_video_r1_dataset
from trl.trainer.grpo_config import GRPOConfig
from data.collators import collate_for_grpo

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="google/gemma-3-4b-it")
    p.add_argument("--dataset_source", type=str, default="Video-R1/Video-R1-data", help="HF dataset repo or local path")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--eval_split", type=str, default="validation")
    p.add_argument("--max_frames", type=int, default=8)
    p.add_argument("--output_dir", type=str, default="outputs/grpo_multimodal")
    p.add_argument("--specs_dir", type=str, default="specs")
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--num_generations", type=int, default=2)
    p.add_argument("--steps_per_generation", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--use_vllm", action="store_true", help="Enable vLLM (disables internal consistency metrics)")
    p.add_argument("--dry-run", action="store_true", help="Resolve components but do not train")
    return p.parse_args()


def parse_solution_letter(solution: str | None) -> str | None:
    if not solution:
        return None
    # e.g., "<answer>A</answer>" → "A"
    for ch in ["A", "B", "C", "D", "E"]:
        if ch in solution:
            return ch
    return None


def multiple_choice_reward(prompts: List[Any], completions: List[str], completion_ids: List[List[int]], metadata: List[Dict[str, Any]], **kwargs) -> List[float]:
    rewards: List[float] = []
    for completion, meta in zip(completions, metadata):
        letter = parse_solution_letter(meta.get("solution") if isinstance(meta, dict) else None)
        if letter is None:
            rewards.append(0.0)
            continue
        comp_upper = completion.upper()
        # Reward if the option letter appears as a standalone or in tags
        if f" {letter} " in comp_upper or comp_upper.strip().startswith(letter) or f"<{letter}>" in comp_upper:
            rewards.append(1.0)
        elif f"ANSWER:{letter}" in comp_upper or f"ANSWER: {letter}" in comp_upper:
            rewards.append(1.0)
        else:
            rewards.append(0.0)
    return rewards


def main() -> None:
    args = parse_args()
    spec = SpecificationManager(Path(args.specs_dir))
    training_spec = spec.load_spec("models", "training_specs")

    grpo_args = GRPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        num_generations=args.num_generations,
        steps_per_generation=args.steps_per_generation,
        max_prompt_length=training_spec["grpo"]["max_prompt_length"],
        max_completion_length=training_spec["grpo"]["max_completion_length"],
        temperature=training_spec["grpo"]["temperature"],
        top_p=training_spec["grpo"]["top_p"],
        use_vllm=args.use_vllm,
        log_completions=True,
    )

    base_processor = AutoProcessor.from_pretrained(args.model)
    processing_class = MessagesCapableMultiModalProcessor(base_processor, config={})
    print(type(processing_class))
    # Load datasets and normalize to {prompt, videos, metadata}
    train_ds = load_video_r1_dataset(
        source=args.dataset_source,
        split=args.train_split,
        as_messages=False,
        sample_video_frames=True,
        max_frames=args.max_frames,
        tokenizer=base_processor.tokenizer,
    )
    try:
        eval_ds = load_video_r1_dataset(
            source=args.dataset_source,
            split=args.eval_split,
            as_messages=False,
            sample_video_frames=True,
            max_frames=args.max_frames,
            tokenizer=base_processor.tokenizer,
        )
    except Exception:
        eval_ds = None

    if args.dry_run:
        print("[DRY-RUN] model:", args.model)
        print("[DRY-RUN] train size:", len(train_ds))
        print("[DRY-RUN] eval size:", len(eval_ds) if eval_ds is not None else 0)
        return

    trainer = MultiModalGRPOTrainer(
        model=args.model,
        reward_funcs=multiple_choice_reward,
        args=grpo_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processing_class,
        data_collator=collate_for_grpo,
    )
    trainer.train()


if __name__ == "__main__":
    main()


