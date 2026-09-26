#!/usr/bin/env python3
"""Completion-only SFT on the same frozen prompts used by every DPO arm."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

import torch
import datasets as datasets_library
import peft as peft_library
import transformers as transformers_library
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed

from dehallucination_sdpo.collator import CompletionOnlyCollator
from dehallucination_sdpo.data import (
    adapter_run_config_provenance,
    capture_training_input_snapshot,
    read_records,
    training_implementation_provenance,
    validate_training_artifact_manifest,
    write_policy_manifest,
)
from dehallucination_sdpo.logging_utils import StructuredLogCallback, save_training_artifacts
from dehallucination_sdpo.models import LORA_TARGETS, load_base, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--wandb_project", default="")
    parser.add_argument("--resume_adapter", default="")
    parser.add_argument("--trainer_resume", default="")
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--eval_step", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--logging_nan_inf_filter", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_total_limit", type=int, default=20)
    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument("--max_response_length", type=int, default=256)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_validation_samples", type=int, default=0)
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    if args.num_train_epochs <= 0 or args.learning_rate <= 0:
        raise ValueError("num_train_epochs and learning_rate must be positive")
    if args.eval_step <= 0 or args.logging_steps <= 0 or args.save_total_limit <= 0:
        raise ValueError("eval_step, logging_steps, and save_total_limit must be positive")
    if args.max_prompt_length <= 0 or args.max_response_length <= 0:
        raise ValueError("prompt and response token budgets must be positive")
    if args.max_prompt_length + args.max_response_length > args.cutoff_len:
        raise ValueError("max_prompt_length + max_response_length exceeds cutoff_len")
    if args.max_train_samples < 0 or args.max_validation_samples < 0:
        raise ValueError("sample limits must be non-negative; 0 means all")
    if args.lora_r <= 0 or args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA r/alpha must be positive and dropout must be in [0, 1)")
    artifact = Path(args.artifact_dir).expanduser().resolve()
    for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json"):
        if not (artifact / name).is_file():
            raise FileNotFoundError(artifact / name)
    for label, raw_path in (
        ("resume_adapter", args.resume_adapter),
        ("trainer_resume", args.trainer_resume),
    ):
        if raw_path and not Path(raw_path).expanduser().resolve().exists():
            raise FileNotFoundError(f"{label}: {Path(raw_path).expanduser().resolve()}")
    if args.resume_adapter:
        provenance = adapter_run_config_provenance(
            args.resume_adapter, "continued_sft_initialization"
        )
        if provenance.get("checkpoint_binding_verified") is not True:
            raise ValueError(
                "resume_adapter must have a verified schema-v3 policy_manifest.json "
                "before continued-SFT starts"
            )


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "runtime_provenance": {
            "torch": torch.__version__,
            "transformers": transformers_library.__version__,
            "peft": getattr(peft_library, "__version__", "unknown"),
            "datasets": getattr(datasets_library, "__version__", "unknown"),
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "bf16_supported": (
                torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            ),
        },
    }
    run_config["training_implementation_provenance"] = (
        training_implementation_provenance(run_config)
    )
    run_config["training_input_snapshot"] = capture_training_input_snapshot(
        run_config
    )
    (output / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    artifact = Path(args.artifact_dir).expanduser().resolve()
    validate_training_artifact_manifest(artifact)
    train_rows = read_records(artifact / "train.jsonl")
    valid_rows = read_records(artifact / "validation.jsonl")
    full_split_counts = {"train": len(train_rows), "validation": len(valid_rows)}
    validate_training_artifact_manifest(
        artifact, full_split_counts=full_split_counts
    )
    if args.max_train_samples > 0:
        train_rows = train_rows[:args.max_train_samples]
    if args.max_validation_samples > 0:
        valid_rows = valid_rows[:args.max_validation_samples]
    train_data = Dataset.from_list([
        {"id": row["id"], "prompt": row["prompt"], "chosen": row["chosen"]}
        for row in train_rows
    ]).shuffle(seed=args.seed)
    valid_data = Dataset.from_list([
        {"id": row["id"], "prompt": row["prompt"], "chosen": row["chosen"]}
        for row in valid_rows
    ])
    tokenizer = load_tokenizer(args.model_name)
    tokenizer.padding_side = "right"
    model = load_base(args.model_name, args.load_in_4bit)
    model.config.use_cache = False
    if args.load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.resume_adapter:
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=LORA_TARGETS,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        ))
    model.print_trainable_parameters()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kwargs = dict(
        output_dir=args.output_dir,
        run_name=args.run_name,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit" if torch.cuda.is_available() else "adamw_torch",
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        logging_steps=args.logging_steps,
        logging_nan_inf_filter=args.logging_nan_inf_filter,
        eval_steps=args.eval_step,
        save_steps=args.eval_step,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to="wandb" if args.wandb_project else "none",
        seed=args.seed,
        data_seed=args.seed,
    )
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    signature = inspect.signature(TrainingArguments.__init__).parameters
    kwargs["eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"] = "steps"
    training_args = TrainingArguments(**kwargs)
    collator = CompletionOnlyCollator(
        tokenizer,
        max_length=args.cutoff_len,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
    )
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=valid_data,
        data_collator=collator,
        callbacks=[StructuredLogCallback(output / "training_log.jsonl")],
    )
    trainer_signature = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in trainer_signature else "tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    train_result = trainer.train(resume_from_checkpoint=args.trainer_resume or None)
    save_training_artifacts(output, trainer, train_result.metrics)
    trainer.save_model(output)
    final = output / "final_model"
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    validate_training_artifact_manifest(
        artifact, full_split_counts=full_split_counts
    )
    write_policy_manifest(final, output / "run_config.json")
    print(f"Saved SFT adapter to {final}")


if __name__ == "__main__":
    main()
