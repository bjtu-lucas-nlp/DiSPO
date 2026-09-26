#!/usr/bin/env python3
"""Train compute-matched DeHall-SDPO v2 arms without changing the v1 path.

V2 cleanly separates:

* K-negative reference-relative S-DPO (normally K=3);
* raw-policy ListNet/Plackett--Luce ranking over all 20 slate items;
* fixed or primal-dual exact probability-mass control on that slate;
* the original one-trajectory on-policy DeHall support term, when requested.

Every v2 arm scores the full slate and disables training-time dropout so the
raw sequence scores belong to one deterministic policy.  This makes ablations
compute matched and gives the exact-mass term its literal probability meaning.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Dict

import datasets as datasets_library
import peft as peft_library
import torch
import transformers as transformers_library
from datasets import Dataset, Features, Sequence as DatasetSequence, Value
from transformers import TrainingArguments, set_seed

from dehallucination_sdpo.collator_v2 import V2PreferenceCollator
from dehallucination_sdpo.data import (
    adapter_run_config_provenance,
    capture_training_input_snapshot,
    read_records,
    sha256_json,
    training_implementation_provenance,
    validate_training_artifact_manifest,
    validate_training_config_values,
    v2_method_family,
    write_policy_manifest,
)
from dehallucination_sdpo.data_v2 import (
    load_effective_adapter_config,
    preference_rank_view,
    resolve_support_catalog,
    validate_mass_calibration,
    validate_tokenized_full_slates,
)
from dehallucination_sdpo.logging_utils import (
    StructuredLogCallback,
    save_training_artifacts,
)
from dehallucination_sdpo.models import load_policy_and_reference, load_tokenizer
from dehallucination_sdpo.models_v2 import (
    assert_training_dropout_zero,
    zero_training_dropout,
)
from dehallucination_sdpo.trainer_v2 import DehallucinationSDPOV2Trainer
from dehallucination_sdpo.trie import build_catalog_trie


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--sft_adapter", required=True)
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--wandb_project", default="")
    parser.add_argument("--trainer_resume", default="")
    parser.add_argument("--seed", type=int, default=1958)

    parser.add_argument(
        "--preference_neg_num",
        "--neg_num",
        dest="preference_neg_num",
        type=int,
        default=3,
        help="Negatives used by reference-relative S-DPO (the --neg_num alias is accepted)",
    )
    parser.add_argument("--rank_neg_num", type=int, default=19)
    parser.add_argument("--slate_size", type=int, default=20)
    parser.add_argument(
        "--min_slate_size",
        type=int,
        default=19,
        help="Minimum real prompt-slate cardinality accepted; slate_size is capacity",
    )
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lambda_nll", type=float, default=0.0)
    parser.add_argument("--lambda_sequence_nll", type=float, default=0.0)
    parser.add_argument("--lambda_floor", type=float, default=0.0)
    parser.add_argument("--floor_margin", type=float, default=0.0)

    parser.add_argument("--rank_loss", choices=["none", "policy_listnet"], default="none")
    parser.add_argument("--lambda_rank", type=float, default=0.0)
    parser.add_argument("--rank_temperature", type=float, default=1.0)
    parser.add_argument("--slate_mass_mode", choices=["none", "fixed", "dual"], default="none")
    parser.add_argument(
        "--lambda_slate_mass",
        type=float,
        default=0.0,
        help="Fixed mass weight, or initial dual multiplier in dual mode",
    )
    parser.add_argument(
        "--slate_mass_budget",
        type=float,
        default=0.0,
        help="Constraint budget in nats for E[-log prompt-slate mass]",
    )
    parser.add_argument(
        "--slate_mass_budget_rule",
        choices=[
            "not_applicable",
            "fixed_nats",
            "preserve_sft_validation_mean",
        ],
        default="not_applicable",
        help=(
            "Preregistered budget-selection rule. The preserve rule permits a "
            "seed-specific numerical budget only when it exactly equals that "
            "seed's bound SFT validation mean."
        ),
    )
    parser.add_argument("--slate_mass_dual_lr", type=float, default=0.01)
    parser.add_argument("--slate_mass_dual_max", type=float, default=100.0)
    parser.add_argument(
        "--slate_mass_calibration_json",
        default="",
        help="Required in dual mode; generated from coherent SFT validation scoring",
    )

    # These are the original v1 DeHall controls.  Keeping their names makes a
    # full model and every factorial ablation launchable from the same v2 code.
    parser.add_argument("--lambda_support", type=float, default=0.0)
    parser.add_argument(
        "--support_source",
        choices=["none", "chosen_static", "on_policy"],
        default="none",
    )
    parser.add_argument(
        "--support_prefix_mode", choices=["all_alive", "first_exit"], default="all_alive"
    )
    parser.add_argument(
        "--support_catalog_path",
        default="",
        help="Optional deployment-time/ex-ante catalog used by the trie support term",
    )
    parser.add_argument(
        "--support_catalog_scope",
        default="",
        help="Required provenance label when --support_catalog_path is supplied",
    )
    parser.add_argument("--support_ooc_only", action="store_true")
    parser.add_argument(
        "--support_reduction", choices=["trajectory_sum", "prefix_mean"], default="trajectory_sum"
    )
    parser.add_argument("--max_support_prefixes", type=int, default=0)
    parser.add_argument("--support_warmup_steps", type=int, default=0)
    parser.add_argument("--sample_max_new_tokens", type=int, default=64)
    parser.add_argument("--sample_temperature", type=float, default=1.0)
    parser.add_argument("--sample_top_p", type=float, default=0.9)
    parser.add_argument(
        "--sample_top_k", type=int, default=None,
        help="Optional on-policy top-k cutoff; omitted inherits the checkpoint, 0 disables top-k.",
    )
    parser.add_argument(
        "--sample_do_sample", action=argparse.BooleanOptionalAction, default=True
    )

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
    parser.add_argument("--max_grad_norm", type=float, default=0.3)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--eval_step", type=float, default=0.1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument(
        "--logging_nan_inf_filter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--save_total_limit", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_validation_samples", type=int, default=0)
    parser.add_argument(
        "--load_in_4bit", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--preference_micro_batch_size", type=int, default=20)
    parser.add_argument(
        "--cache_reference_logps",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def _require_nonempty(args: argparse.Namespace) -> None:
    fields = ("model_name", "sft_adapter", "artifact_dir", "output_dir", "run_name")
    empty = [field for field in fields if not str(getattr(args, field)).strip()]
    if empty:
        raise ValueError(
            "Required arguments expanded to empty strings: " + ", ".join(empty)
        )


def validate_args(args: argparse.Namespace) -> Dict[str, Any]:
    _require_nonempty(args)
    if args.preference_neg_num <= 0 or args.rank_neg_num <= 0:
        raise ValueError("preference_neg_num and rank_neg_num must be positive")
    if args.preference_neg_num > args.rank_neg_num:
        raise ValueError("preference_neg_num cannot exceed rank_neg_num")
    if (
        args.min_slate_size < 2
        or args.min_slate_size > args.slate_size
        or args.rank_neg_num != args.slate_size - 1
    ):
        raise ValueError("rank_neg_num must equal slate_size - 1")
    if not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("beta must be finite and positive")
    nonnegative = (
        args.lambda_nll,
        args.lambda_sequence_nll,
        args.lambda_floor,
        args.lambda_support,
        args.lambda_rank,
        args.lambda_slate_mass,
        args.slate_mass_budget,
    )
    if not all(math.isfinite(value) and value >= 0 for value in nonnegative):
        raise ValueError("All objective weights and the mass budget must be finite/non-negative")
    if (args.lambda_rank > 0) != (args.rank_loss == "policy_listnet"):
        raise ValueError("lambda_rank and rank_loss are inconsistent")
    if not math.isfinite(args.rank_temperature) or args.rank_temperature <= 0:
        raise ValueError("rank_temperature must be finite and positive")
    if args.slate_mass_mode == "none" and args.lambda_slate_mass != 0:
        raise ValueError("mass mode none requires lambda_slate_mass=0")
    if args.slate_mass_mode == "fixed" and args.lambda_slate_mass <= 0:
        raise ValueError("fixed mass mode requires lambda_slate_mass>0")
    if (args.slate_mass_mode == "dual") != bool(
        str(args.slate_mass_calibration_json).strip()
    ):
        raise ValueError(
            "Dual mode requires exactly one --slate_mass_calibration_json; "
            "non-dual modes must not provide it"
        )
    if args.slate_mass_mode == "dual" and args.slate_mass_budget_rule == "not_applicable":
        raise ValueError("Dual mode requires --slate_mass_budget_rule")
    if args.slate_mass_mode != "dual" and args.slate_mass_budget_rule != "not_applicable":
        raise ValueError("Only dual mode may specify --slate_mass_budget_rule")
    if args.slate_mass_dual_lr <= 0 or args.slate_mass_dual_max <= 0:
        raise ValueError("dual learning rate and maximum must be positive")
    if args.lambda_slate_mass > args.slate_mass_dual_max:
        raise ValueError("initial/fixed mass weight exceeds dual maximum")
    if (args.lambda_support > 0) != (args.support_source != "none"):
        raise ValueError("lambda_support and support_source are inconsistent")
    if args.support_ooc_only and args.support_source != "on_policy":
        raise ValueError("support_ooc_only requires on_policy support")
    if args.max_support_prefixes < 0 or args.support_warmup_steps < 0:
        raise ValueError("support prefix/warmup limits must be non-negative")
    if args.sample_max_new_tokens <= 0 or args.sample_temperature <= 0:
        raise ValueError("sampling length and temperature must be positive")
    if not 0 < args.sample_top_p <= 1:
        raise ValueError("sample_top_p must be in (0,1]")
    if args.sample_top_k is not None and (
        isinstance(args.sample_top_k, bool)
        or not isinstance(args.sample_top_k, int)
        or args.sample_top_k < 0
    ):
        raise ValueError("sample_top_k must be a non-negative integer or None")
    positive = (
        args.cutoff_len,
        args.max_prompt_length,
        args.max_response_length,
        args.batch_size,
        args.eval_batch_size,
        args.gradient_accumulation_steps,
        args.num_train_epochs,
        args.learning_rate,
        args.max_grad_norm,
        args.eval_step,
        args.logging_steps,
        args.save_total_limit,
        args.preference_micro_batch_size,
    )
    if not all(math.isfinite(float(value)) and float(value) > 0 for value in positive):
        raise ValueError("Training lengths, batch sizes, rates, and cadences must be positive")
    if args.max_prompt_length + args.max_response_length > args.cutoff_len:
        raise ValueError("max_prompt_length + max_response_length exceeds cutoff_len")
    if not 0 <= args.warmup_ratio <= 1 or args.weight_decay < 0:
        raise ValueError("warmup_ratio must be in [0,1] and weight_decay non-negative")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("max_steps must be -1 or positive")
    if args.max_train_samples < 0 or args.max_validation_samples < 0:
        raise ValueError("sample limits must be non-negative; zero means all")

    artifact = Path(args.artifact_dir).expanduser().resolve()
    for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json"):
        if not (artifact / name).is_file():
            raise FileNotFoundError(artifact / name)
    adapter = Path(args.sft_adapter).expanduser().resolve()
    if not adapter.is_dir():
        raise FileNotFoundError(f"sft_adapter: {adapter}")
    sft_provenance = adapter_run_config_provenance(
        str(adapter), "v2_preference_sft_initialization"
    )
    if sft_provenance.get("checkpoint_binding_verified") is not True:
        raise ValueError("sft_adapter must have a verified schema-v3 policy_manifest.json")
    if int(sft_provenance.get("training_seed", -1)) != int(args.seed):
        raise ValueError(
            "The v2 run and its SFT initialization must use the same training seed"
        )
    if args.trainer_resume:
        resume = Path(args.trainer_resume).expanduser().resolve()
        if not resume.is_dir():
            raise FileNotFoundError(f"trainer_resume: {resume}")
        output = Path(args.output_dir).expanduser().resolve()
        if resume.parent != output or not resume.name.startswith("checkpoint-"):
            raise ValueError("trainer_resume must be checkpoint-N directly under output_dir")
    return sft_provenance


def _runtime_provenance() -> Dict[str, Any]:
    return {
        "torch": torch.__version__,
        "transformers": transformers_library.__version__,
        "peft": getattr(peft_library, "__version__", "unknown"),
        "datasets": getattr(datasets_library, "__version__", "unknown"),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "bf16_supported": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    }


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".in_progress")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _identity_label(args: argparse.Namespace) -> str:
    if (
        args.rank_temperature == 1.0
        and args.slate_mass_mode == "fixed"
        and args.lambda_rank == args.lambda_slate_mass
        and args.lambda_rank > 0
    ):
        return "equal_weight_tau1_rank_plus_mass_equals_scaled_chosen_sequence_nll"
    return "not_equal_weight_fixed_tau1_identity"


def _base_run_config(
    args: argparse.Namespace,
    *,
    artifact_manifest: Dict[str, Any],
    effective_adapter: Dict[str, Any],
    dropout_override: Dict[str, Any],
    slate_validation: Dict[str, Any],
    support_catalog_provenance: Dict[str, Any],
    mass_calibration_provenance: Dict[str, Any] | None,
) -> Dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    optimizer_name = "paged_adamw_32bit" if torch.cuda.is_available() else "adamw_torch"
    config: Dict[str, Any] = {
        **vars(args),
        "objective_schema_version": 2,
        "training_entrypoint": "scripts/train_v2.py",
        "neg_num": int(args.preference_neg_num),
        "preference_neg_num": int(args.preference_neg_num),
        "rank_neg_num": int(args.rank_neg_num),
        "slate_size": int(args.slate_size),
        "slate_cardinality_mode": "per_example_full_prompt_slate",
        "slate_derivation_schema_version": 1,
        "rank_candidate_source": "frozen_prompt_candidates_minus_chosen",
        "rank_candidate_order": (
            "frozen_negative_pool_then_remaining_frozen_candidate_order"
        ),
        "preference_negative_source": "frozen_negative_pool_prefix_k",
        "slate_size_min": int(slate_validation["slate_size_min"]),
        "slate_size_max": int(slate_validation["slate_size_max"]),
        "rank_neg_num_min": int(slate_validation["rank_neg_num_min"]),
        "rank_neg_num_max": int(slate_validation["rank_neg_num_max"]),
        "slate_size_distribution": slate_validation[
            "slate_size_distribution"
        ],
        "slate_padding_strategy": (
            "chosen_copy_in_capacity_slot_masked_from_all_objectives"
        ),
        "slate_mass_scope": (
            "current_slate" if args.slate_mass_mode != "none" else "none"
        ),
        "slate_mass_valid_set": "prompt_slate",
        "slate_mass_calibration_provenance": mass_calibration_provenance,
        "support_valid_set": support_catalog_provenance["origin"],
        "support_catalog_scope": support_catalog_provenance["scope"],
        "support_catalog_provenance": support_catalog_provenance,
        "candidate_forward_mode": "zero_dropout",
        "candidate_batch_layout": "example_major_complete_response_set",
        "full_slate_diagnostics": True,
        "effective_adapter_config": effective_adapter,
        "dropout_override": dropout_override,
        "slate_validation": slate_validation,
        "sequence_score_definition": {
            "response_only": True,
            "includes_eos": True,
            "length_normalized": False,
            "reference_relative": False,
            "dtype_for_logsumexp": "float32",
        },
        "rank_mass_identity": _identity_label(args),
        "checkpoint_selection": "final",
        "max_grad_norm": float(args.max_grad_norm),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "optimizer_name": optimizer_name,
        "effective_global_batch_size": (
            world_size * args.batch_size * args.gradient_accumulation_steps
        ),
        # Compatibility fields reflect the adapter that is actually loaded;
        # unlike v1, these values are never copied from ineffective CLI flags.
        "lora_r": int(effective_adapter["r"]),
        "lora_alpha": int(effective_adapter["lora_alpha"]),
        "lora_dropout": float(effective_adapter["lora_dropout"]),
        "runtime_provenance": _runtime_provenance(),
        "resume_history": [],
    }
    config["method_family"] = v2_method_family(config)
    return config


def _prepare_run_config(output: Path, candidate: Dict[str, Any], resume: str) -> Dict[str, Any]:
    path = output / "run_config.json"
    mutable = {
        "resume_history",
        "determinism_probe",
        "selected_checkpoint_step",
        "selected_checkpoint_reason",
        "final_v2_state",
        "final_v2_state_sha256",
    }
    if not resume:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"Fresh v2 output_dir is not empty: {output}. Use --trainer_resume or a new directory."
            )
        output.mkdir(parents=True, exist_ok=True)
        candidate["training_implementation_provenance"] = (
            training_implementation_provenance(candidate)
        )
        candidate["training_input_snapshot"] = capture_training_input_snapshot(candidate)
        _atomic_json(path, candidate)
        return candidate

    if not path.is_file():
        raise FileNotFoundError(f"Resume output is missing immutable run_config: {path}")
    existing = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"{path} must contain a JSON object")
    if "final_v2_state" in existing:
        raise ValueError("Refusing to resume a run already marked complete")
    candidate["trainer_resume"] = existing.get("trainer_resume", "")
    candidate["training_implementation_provenance"] = (
        training_implementation_provenance(candidate)
    )
    candidate["training_input_snapshot"] = capture_training_input_snapshot(candidate)
    old_immutable = {key: value for key, value in existing.items() if key not in mutable}
    new_immutable = {key: value for key, value in candidate.items() if key not in mutable}
    if old_immutable != new_immutable:
        changed = sorted(
            key
            for key in set(old_immutable) | set(new_immutable)
            if old_immutable.get(key) != new_immutable.get(key)
        )
        raise ValueError(f"Resume configuration/code/input drift detected: {changed}")
    history = list(existing.get("resume_history", []))
    history.append(
        {
            "checkpoint": str(Path(resume).expanduser().resolve()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    existing["resume_history"] = history
    _atomic_json(path, existing)
    return existing


def _dataset_features(max_slate_size: int) -> Features:
    fields: Dict[str, Any] = {
        "id": Value("string"),
        "prompt": Value("string"),
        "chosen": Value("string"),
        "response_mask": DatasetSequence(Value("bool"), length=max_slate_size),
        "actual_slate_size": Value("int32"),
    }
    for index in range(1, max_slate_size):
        fields[f"rejected{index}"] = Value("string")
    return Features(fields)


def _view_distribution(rows: list[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        key = str(int(row["actual_slate_size"]))
        counts[key] = counts.get(key, 0) + 1
    return {key: counts[key] for key in sorted(counts, key=int)}


def main() -> None:
    args = parse_args()
    sft_provenance = validate_args(args)
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    set_seed(args.seed)
    output = Path(args.output_dir).expanduser().resolve()
    artifact_dir = Path(args.artifact_dir).expanduser().resolve()

    artifact_manifest, _ = validate_training_artifact_manifest(artifact_dir)
    raw_train = read_records(artifact_dir / "train.jsonl")
    raw_validation = read_records(artifact_dir / "validation.jsonl")
    full_split_counts = {"train": len(raw_train), "validation": len(raw_validation)}
    artifact_manifest, artifact_hashes = validate_training_artifact_manifest(
        artifact_dir, full_split_counts=full_split_counts
    )
    if sft_provenance.get("training_artifact_content_sha256") != sha256_json(
        artifact_hashes
    ):
        raise ValueError("SFT initialization and v2 training artifact content differ")

    tokenizer = load_tokenizer(args.model_name)
    tokenizer.padding_side = "left"
    train_validation = validate_tokenized_full_slates(
        raw_train,
        tokenizer,
        slate_size=args.slate_size,
        rank_neg_num=args.rank_neg_num,
        preference_neg_num=args.preference_neg_num,
        min_slate_size=args.min_slate_size,
        max_response_length=args.max_response_length,
    )
    valid_validation = validate_tokenized_full_slates(
        raw_validation,
        tokenizer,
        slate_size=args.slate_size,
        rank_neg_num=args.rank_neg_num,
        preference_neg_num=args.preference_neg_num,
        min_slate_size=args.min_slate_size,
        max_response_length=args.max_response_length,
    )
    observed_sizes = sorted(
        {
            *[int(value) for value in train_validation["slate_size_distribution"]],
            *[int(value) for value in valid_validation["slate_size_distribution"]],
        }
    )
    if not observed_sizes:
        raise ValueError("V2 frozen train/validation splits are empty")
    validation_observed_sizes = sorted(
        int(value) for value in valid_validation["slate_size_distribution"]
    )
    if not validation_observed_sizes:
        raise ValueError("V2 frozen validation split is empty")
    slate_validation = {
        "n_examples": train_validation["n_examples"] + valid_validation["n_examples"],
        "train_examples": train_validation["n_examples"],
        "validation_examples": valid_validation["n_examples"],
        "slate_size": args.slate_size,
        "slate_size_capacity": args.slate_size,
        "slate_size_min": min(observed_sizes),
        "slate_size_max": max(observed_sizes),
        "rank_neg_num_min": min(observed_sizes) - 1,
        "rank_neg_num_max": max(observed_sizes) - 1,
        "slate_size_distribution": {
            "train": train_validation["slate_size_distribution"],
            "validation": valid_validation["slate_size_distribution"],
        },
        "max_response_tokens_with_eos": max(
            train_validation["max_response_tokens_with_eos"],
            valid_validation["max_response_tokens_with_eos"],
        ),
        "duplicate_surface_slates": 0,
        "duplicate_token_event_slates": 0,
        "truncated_responses": 0,
        "chosen_occurrence_violations": 0,
        "preference_pool_violations": 0,
        "masked_padding_violations": 0,
    }
    support_catalog, support_catalog_provenance = resolve_support_catalog(
        support_catalog_path=args.support_catalog_path,
        support_catalog_scope=args.support_catalog_scope,
        artifact_dir=artifact_dir,
        artifact_manifest=artifact_manifest,
        rows=[*raw_train, *raw_validation],
    )
    mass_calibration_provenance = None
    if args.slate_mass_mode == "dual":
        mass_calibration_provenance = validate_mass_calibration(
            args.slate_mass_calibration_json,
            slate_size=args.slate_size,
            min_slate_size=min(validation_observed_sizes),
            expected_slate_size_distribution=valid_validation[
                "slate_size_distribution"
            ],
            selected_budget_nats=args.slate_mass_budget,
            budget_selection_rule=args.slate_mass_budget_rule,
            sft_adapter_sha256=str(
                sft_provenance["sft_initialization_adapter_sha256"]
            ),
            training_artifact_content_sha256=str(
                sft_provenance["training_artifact_content_sha256"]
            ),
            load_in_4bit=args.load_in_4bit,
        )

    train_rows = preference_rank_view(
        raw_train,
        preference_neg_num=args.preference_neg_num,
        rank_neg_num=args.rank_neg_num,
        slate_size=args.slate_size,
        min_slate_size=args.min_slate_size,
    )
    valid_rows = preference_rank_view(
        raw_validation,
        preference_neg_num=args.preference_neg_num,
        rank_neg_num=args.rank_neg_num,
        slate_size=args.slate_size,
        min_slate_size=args.min_slate_size,
    )
    all_train_rows = train_rows
    all_valid_rows = valid_rows
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_validation_samples:
        valid_rows = valid_rows[: args.max_validation_samples]
    if not train_rows or not valid_rows:
        raise ValueError("V2 train and validation views must both be non-empty")
    slate_validation["effective_slate_size_distribution"] = {
        "train": _view_distribution(train_rows),
        "validation": _view_distribution(valid_rows),
    }
    features = _dataset_features(args.slate_size)
    train_dataset = Dataset.from_list(train_rows, features=features).shuffle(
        seed=args.seed
    )
    valid_dataset = Dataset.from_list(valid_rows, features=features)

    effective_adapter = load_effective_adapter_config(args.sft_adapter)
    policy, reference = load_policy_and_reference(
        args.model_name,
        args.sft_adapter,
        args.load_in_4bit,
        args.gradient_checkpointing,
        int(effective_adapter["r"]),
        int(effective_adapter["lora_alpha"]),
        float(effective_adapter["lora_dropout"]),
    )
    dropout_override = zero_training_dropout(policy)
    assert_training_dropout_zero(policy)
    policy.print_trainable_parameters()

    candidate_config = _base_run_config(
        args,
        artifact_manifest=artifact_manifest,
        effective_adapter=effective_adapter,
        dropout_override=dropout_override,
        slate_validation=slate_validation,
        support_catalog_provenance=support_catalog_provenance,
        mass_calibration_provenance=mass_calibration_provenance,
    )
    if candidate_config["rank_mass_identity"].startswith("equal_weight"):
        print(
            "WARNING: tau=1 with equal fixed rank/mass weights is exactly a scaled "
            "chosen sequence NLL component; treat this run as the NLL control."
        )
    if (
        args.support_source != "none"
        and candidate_config["support_catalog_scope"] == "observed_union"
    ):
        print(
            "WARNING: the legacy on-policy trie uses an observed-union catalog. "
            "Keep this provenance label in the paper and use an authoritative "
            "ex-ante item catalog for a leakage-free formal support arm."
        )

    trie = build_catalog_trie(
        support_catalog, tokenizer, include_leading_space_variant=True
    )
    print(
        f"method={candidate_config['method_family']} train={len(train_dataset)} "
        f"validation={len(valid_dataset)} support_catalog={len(support_catalog)} "
        f"scope={support_catalog_provenance['scope']} {trie.summary()}"
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    optimizer_name = str(candidate_config["optimizer_name"])
    training_kwargs = dict(
        output_dir=str(output),
        run_name=args.run_name,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=optimizer_name,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        logging_steps=args.logging_steps,
        logging_nan_inf_filter=args.logging_nan_inf_filter,
        eval_steps=args.eval_step,
        save_strategy="steps",
        save_steps=args.eval_step,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=False,
        remove_unused_columns=False,
        report_to="wandb" if args.wandb_project else "none",
        ddp_find_unused_parameters=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    signature = inspect.signature(TrainingArguments.__init__).parameters
    training_kwargs[
        "eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"
    ] = "steps"
    training_args = TrainingArguments(**training_kwargs)
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    collator = V2PreferenceCollator(
        tokenizer,
        max_length=args.cutoff_len,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        max_slate_size=args.slate_size,
        preference_neg_num=args.preference_neg_num,
    )
    trainer = DehallucinationSDPOV2Trainer(
        model=policy,
        ref_model=reference,
        tokenizer=tokenizer,
        trie=trie,
        args=training_args,
        data_collator=collator,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        preference_neg_num=args.preference_neg_num,
        rank_neg_num=args.rank_neg_num,
        slate_size=args.slate_size,
        rank_loss=args.rank_loss,
        lambda_rank=args.lambda_rank,
        rank_temperature=args.rank_temperature,
        lambda_sequence_nll=args.lambda_sequence_nll,
        slate_mass_mode=args.slate_mass_mode,
        lambda_slate_mass=args.lambda_slate_mass,
        slate_mass_budget=args.slate_mass_budget,
        slate_mass_dual_lr=args.slate_mass_dual_lr,
        slate_mass_dual_max=args.slate_mass_dual_max,
        candidate_forward_mode="zero_dropout",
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
        callbacks=[StructuredLogCallback(output / "training_log.jsonl")],
    )
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        _prepare_run_config(output, candidate_config, args.trainer_resume)
    trainer.accelerator.wait_for_everyone()
    run_config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    cuda_devices = []
    if torch.cuda.is_available():
        cuda_devices = [torch.cuda.current_device()]
    probe_rows: Dict[int, Dict[str, Any]] = {}
    for row in [*all_train_rows, *all_valid_rows]:
        probe_rows.setdefault(int(row["actual_slate_size"]), row)
    expected_probe_sizes = sorted(observed_sizes)
    if sorted(probe_rows) != expected_probe_sizes:
        raise RuntimeError(
            "Could not select one deterministic-scoring probe for every observed "
            f"slate size: expected={expected_probe_sizes}, found={sorted(probe_rows)}"
        )
    probe_results: Dict[str, Dict[str, float]] = {}
    for slate_cardinality in expected_probe_sizes:
        probe_batch = collator([probe_rows[slate_cardinality]])
        probe_batch = {
            key: value.to(trainer.accelerator.device)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in probe_batch.items()
        }
        with torch.random.fork_rng(devices=cuda_devices):
            probe_results[str(slate_cardinality)] = (
                trainer.assert_candidate_scoring_deterministic(probe_batch)
            )
    if trainer.is_world_process_zero():
        run_config["determinism_probe"] = {
            "passed": True,
            "training_mode": True,
            "probe_slate_sizes": expected_probe_sizes,
            "probe_forward_slots": args.slate_size,
            "micro_batch_sizes_compared": [1, args.preference_micro_batch_size],
            "same_partition_repeat_max_abs": max(
                value["same_partition_repeat_max_abs"]
                for value in probe_results.values()
            ),
            "cross_partition_diagnostic_max_abs": max(
                value["cross_partition_diagnostic_max_abs"]
                for value in probe_results.values()
            ),
            "absolute_repeat_tolerance": max(
                value["absolute_repeat_tolerance"]
                for value in probe_results.values()
            ),
            "full_slate_log_mass_max": max(
                value["full_slate_log_mass_max"]
                for value in probe_results.values()
            ),
            "full_slate_log_mass_min": min(
                value["full_slate_log_mass_min"]
                for value in probe_results.values()
            ),
            "per_slate_size": probe_results,
            "cross_partition_is_diagnostic_only": True,
        }
        _atomic_json(output / "run_config.json", run_config)
    trainer.accelerator.wait_for_everyone()
    run_config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    set_seed(args.seed)
    if args.trainer_resume:
        trainer.load_v2_state(args.trainer_resume)
    train_result = trainer.train(resume_from_checkpoint=args.trainer_resume or None)
    if trainer._dual_pending_count != 0:
        raise RuntimeError("Training ended with a partial dual accumulation state")
    save_training_artifacts(output, trainer, train_result.metrics)
    trainer.accelerator.wait_for_everyone()
    final = output / "final_adapter"
    if trainer.is_world_process_zero():
        trainer.model.save_pretrained(final)
        tokenizer.save_pretrained(final)
        trainer.save_v2_state(final)
        trainer.save_v2_state(output)
        final_state = trainer.v2_state_dict()
        run_config["selected_checkpoint_step"] = int(trainer.state.global_step)
        run_config["selected_checkpoint_reason"] = "prespecified_final_optimizer_step"
        run_config["final_v2_state"] = final_state
        run_config["final_v2_state_sha256"] = sha256_json(final_state)
        _atomic_json(output / "run_config.json", run_config)
        validate_training_config_values(run_config)
        validate_training_artifact_manifest(
            artifact_dir, full_split_counts=full_split_counts
        )
        _, final_support_catalog_provenance = resolve_support_catalog(
            support_catalog_path=args.support_catalog_path,
            support_catalog_scope=args.support_catalog_scope,
            artifact_dir=artifact_dir,
            artifact_manifest=artifact_manifest,
            rows=[*raw_train, *raw_validation],
        )
        if final_support_catalog_provenance != support_catalog_provenance:
            raise RuntimeError("Support catalog changed during v2 training")
        if args.slate_mass_mode == "dual":
            final_mass_calibration = validate_mass_calibration(
                args.slate_mass_calibration_json,
                slate_size=args.slate_size,
                min_slate_size=min(validation_observed_sizes),
                expected_slate_size_distribution=valid_validation[
                    "slate_size_distribution"
                ],
                selected_budget_nats=args.slate_mass_budget,
                budget_selection_rule=args.slate_mass_budget_rule,
                sft_adapter_sha256=str(
                    sft_provenance["sft_initialization_adapter_sha256"]
                ),
                training_artifact_content_sha256=str(
                    sft_provenance["training_artifact_content_sha256"]
                ),
                load_in_4bit=args.load_in_4bit,
            )
            if (
                final_mass_calibration != mass_calibration_provenance
                or run_config.get("slate_mass_calibration_provenance")
                != final_mass_calibration
            ):
                raise RuntimeError("Mass calibration provenance changed during v2 training")
        write_policy_manifest(final, output / "run_config.json")
        print(f"Saved manifest-bound v2 adapter to {final}")
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
