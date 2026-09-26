#!/usr/bin/env python3
"""Train controlled S-DPO and dehallucination baselines from one entry point."""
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
from transformers import TrainingArguments, set_seed

from dehallucination_sdpo.collator import PreferenceCollator
from dehallucination_sdpo.data import (
    adapter_run_config_provenance,
    capture_training_input_snapshot,
    load_catalog,
    preference_view,
    read_records,
    training_implementation_provenance,
    validate_training_artifact_manifest,
    write_policy_manifest,
)
from dehallucination_sdpo.logging_utils import StructuredLogCallback, save_training_artifacts
from dehallucination_sdpo.models import load_policy_and_reference, load_tokenizer
from dehallucination_sdpo.trainer import DehallucinationSDPOTrainer
from dehallucination_sdpo.trie import build_catalog_trie


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--sft_adapter", required=True, help="SFT adapter used for both policy and reference")
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--wandb_project", default="")
    parser.add_argument("--trainer_resume", default="")
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--neg_num", type=int, default=3)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lambda_nll", type=float, default=0.0)
    parser.add_argument("--lambda_floor", type=float, default=0.0)
    parser.add_argument("--floor_margin", type=float, default=0.0)
    parser.add_argument("--lambda_support", type=float, default=0.0)
    parser.add_argument("--support_source", choices=["none", "chosen_static", "on_policy"], default="none")
    parser.add_argument("--support_prefix_mode", choices=["all_alive", "first_exit"], default="all_alive")
    parser.add_argument("--support_ooc_only", action="store_true")
    parser.add_argument("--support_reduction", choices=["trajectory_sum", "prefix_mean"], default="trajectory_sum")
    parser.add_argument("--max_support_prefixes", type=int, default=0)
    parser.add_argument("--support_warmup_steps", type=int, default=0)
    parser.add_argument("--sample_max_new_tokens", type=int, default=64)
    parser.add_argument("--sample_temperature", type=float, default=1.0)
    parser.add_argument("--sample_top_p", type=float, default=0.9)
    parser.add_argument(
        "--sample_top_k", type=int, default=None,
        help="Optional on-policy top-k cutoff; omitted inherits the checkpoint, 0 disables top-k.",
    )
    parser.add_argument("--sample_do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument("--max_response_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--eval_step", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--logging_nan_inf_filter", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_total_limit", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_validation_samples", type=int, default=0)
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--preference_micro_batch_size", type=int, default=4)
    parser.add_argument("--cache_reference_logps", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    required_text = {
        "model_name": args.model_name,
        "sft_adapter": args.sft_adapter,
        "artifact_dir": args.artifact_dir,
        "output_dir": args.output_dir,
        "run_name": args.run_name,
    }
    empty = [name for name, value in required_text.items() if not str(value).strip()]
    if empty:
        raise ValueError(
            "Required path/name arguments expanded to an empty string: "
            + ", ".join(empty)
            + ". Check the EXP_* shell variables before launching training."
        )
    if args.neg_num <= 0 or args.beta <= 0:
        raise ValueError("neg_num and beta must be positive")
    if min(args.lambda_nll, args.lambda_floor, args.lambda_support) < 0:
        raise ValueError("regularization weights must be non-negative")
    if args.lambda_support > 0 and args.support_source == "none":
        raise ValueError("lambda_support > 0 requires a non-none support_source")
    if args.lambda_support == 0 and args.support_source != "none":
        raise ValueError("non-none support_source requires lambda_support > 0")
    if args.support_ooc_only and args.support_source != "on_policy":
        raise ValueError("support_ooc_only is meaningful only with on_policy samples")
    if args.support_warmup_steps < 0 or args.max_support_prefixes < 0:
        raise ValueError("support step/prefix limits must be non-negative")
    if args.sample_max_new_tokens <= 0 or args.sample_temperature <= 0:
        raise ValueError("sampling length and temperature must be positive")
    if not 0 < args.sample_top_p <= 1:
        raise ValueError("sample_top_p must be in (0, 1]")
    if args.sample_top_k is not None and (
        isinstance(args.sample_top_k, bool)
        or not isinstance(args.sample_top_k, int)
        or args.sample_top_k < 0
    ):
        raise ValueError("sample_top_k must be a non-negative integer or None")
    if min(args.batch_size, args.eval_batch_size, args.gradient_accumulation_steps) <= 0:
        raise ValueError("batch sizes and gradient_accumulation_steps must be positive")
    if args.preference_micro_batch_size <= 0:
        raise ValueError("preference_micro_batch_size must be positive")
    if args.num_train_epochs <= 0 or args.learning_rate <= 0:
        raise ValueError("num_train_epochs and learning_rate must be positive")
    if not 0 <= args.warmup_ratio <= 1 or args.weight_decay < 0:
        raise ValueError("warmup_ratio must be in [0, 1] and weight_decay non-negative")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("max_steps must be -1 or a positive integer")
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
    adapter = Path(args.sft_adapter).expanduser().resolve()
    if not adapter.is_dir():
        raise FileNotFoundError(f"sft_adapter: {adapter}")
    sft_provenance = adapter_run_config_provenance(
        args.sft_adapter, "preference_sft_initialization"
    )
    if sft_provenance.get("checkpoint_binding_verified") is not True:
        raise ValueError(
            "sft_adapter must have a verified schema-v3 policy_manifest.json before "
            "DPO/SDPO/DeHall-SDPO training starts"
        )
    if args.trainer_resume and not Path(args.trainer_resume).expanduser().resolve().is_dir():
        raise FileNotFoundError(
            f"trainer_resume: {Path(args.trainer_resume).expanduser().resolve()}"
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    output_dir = Path(args.output_dir.strip()).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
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
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    artifact_dir = Path(args.artifact_dir).expanduser().resolve()
    validate_training_artifact_manifest(artifact_dir)
    raw_train_rows = read_records(artifact_dir / "train.jsonl")
    raw_valid_rows = read_records(artifact_dir / "validation.jsonl")
    full_split_counts = {
        "train": len(raw_train_rows),
        "validation": len(raw_valid_rows),
    }
    validate_training_artifact_manifest(
        artifact_dir, full_split_counts=full_split_counts
    )
    train_rows = preference_view(raw_train_rows, args.neg_num)
    valid_rows = preference_view(raw_valid_rows, args.neg_num)
    if args.max_train_samples > 0:
        train_rows = train_rows[:args.max_train_samples]
    if args.max_validation_samples > 0:
        valid_rows = valid_rows[:args.max_validation_samples]
    train_dataset = Dataset.from_list(train_rows).shuffle(seed=args.seed)
    valid_dataset = Dataset.from_list(valid_rows)

    tokenizer = load_tokenizer(args.model_name)
    tokenizer.padding_side = "left"
    catalog = load_catalog(artifact_dir / "catalog.json")
    trie = build_catalog_trie(catalog, tokenizer, include_leading_space_variant=True)
    print(f"train={len(train_dataset)} validation={len(valid_dataset)} catalog={len(catalog)} {trie.summary()}")
    policy, reference = load_policy_and_reference(
        args.model_name,
        args.sft_adapter,
        args.load_in_4bit,
        args.gradient_checkpointing,
        args.lora_r,
        args.lora_alpha,
        args.lora_dropout,
    )
    policy.print_trainable_parameters()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kwargs = dict(
        # Use the same canonical path for our artifacts and Transformers.
        # Passing the original shell value here previously allowed --output_dir
        # "" to reach Trainer even though Path("").resolve() had silently
        # resolved to the current working directory above.
        output_dir=str(output_dir),
        run_name=args.run_name,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit" if torch.cuda.is_available() else "adamw_torch",
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        logging_steps=args.logging_steps,
        logging_nan_inf_filter=args.logging_nan_inf_filter,
        eval_steps=args.eval_step,
        save_strategy="steps",
        save_steps=args.eval_step,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to="wandb" if args.wandb_project else "none",
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    signature = inspect.signature(TrainingArguments.__init__).parameters
    kwargs["eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"] = "steps"
    training_args = TrainingArguments(**kwargs)
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    collator = PreferenceCollator(
        tokenizer,
        max_length=args.cutoff_len,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
    )
    trainer = DehallucinationSDPOTrainer(
        model=policy,
        ref_model=reference,
        tokenizer=tokenizer,
        trie=trie,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        beta=args.beta,
        lambda_nll=args.lambda_nll,
        lambda_floor=args.lambda_floor,
        floor_margin=args.floor_margin,
        lambda_support=args.lambda_support,
        support_source=args.support_source,
        support_prefix_mode=args.support_prefix_mode,
        support_ooc_only=args.support_ooc_only,
        support_reduction=args.support_reduction,
        max_support_prefixes=args.max_support_prefixes,
        support_warmup_steps=args.support_warmup_steps,
        sample_max_new_tokens=args.sample_max_new_tokens,
        sample_temperature=args.sample_temperature,
        sample_top_p=args.sample_top_p,
        sample_top_k=args.sample_top_k,
        sample_do_sample=args.sample_do_sample,
        support_seed=args.seed,
        preference_micro_batch_size=args.preference_micro_batch_size,
        cache_reference_logps=args.cache_reference_logps,
        callbacks=[StructuredLogCallback(output_dir / "training_log.jsonl")],
    )
    train_result = trainer.train(resume_from_checkpoint=args.trainer_resume or None)
    save_training_artifacts(output_dir, trainer, train_result.metrics)
    trainer.save_model(str(output_dir))
    final = output_dir / "final_adapter"
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    validate_training_artifact_manifest(
        artifact_dir, full_split_counts=full_split_counts
    )
    write_policy_manifest(final, output_dir / "run_config.json")
    print(f"Saved final adapter to {final}")


if __name__ == "__main__":
    main()
