"""Deterministic data and prompt utilities for rebuilt recommendation sets."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple


NEW_DATASET_SUBDIRS = {
    "movielens_new": "movielens",
    "yelp_new": "yelp",
    "amazon_book_new": "amazon_book",
    "amazon_movie_new": "amazon_movie",
    "amazon_cd_new": "amazon_cd",
    "amazon_sports_new": "amazon_sports",
}

POLICY_MANIFEST_NAME = "policy_manifest.json"
TRAINING_CONFIG_FIELDS = (
    "objective_schema_version",
    "training_entrypoint",
    "method_family",
    "seed",
    "run_name",
    "model_name",
    "artifact_dir",
    "output_dir",
    "resume_adapter",
    "sft_adapter",
    "trainer_resume",
    "wandb_project",
    "neg_num",
    "preference_neg_num",
    "rank_neg_num",
    "slate_size",
    "min_slate_size",
    "slate_cardinality_mode",
    "slate_derivation_schema_version",
    "rank_candidate_source",
    "rank_candidate_order",
    "preference_negative_source",
    "slate_size_min",
    "slate_size_max",
    "rank_neg_num_min",
    "rank_neg_num_max",
    "slate_size_distribution",
    "slate_padding_strategy",
    "beta",
    "lambda_nll",
    "lambda_floor",
    "floor_margin",
    "lambda_support",
    "support_source",
    "support_prefix_mode",
    "support_ooc_only",
    "support_reduction",
    "support_valid_set",
    "support_catalog_scope",
    "support_catalog_provenance",
    "max_support_prefixes",
    "support_warmup_steps",
    "sample_max_new_tokens",
    "sample_temperature",
    "sample_top_p",
    "sample_top_k",
    "sample_do_sample",
    "cutoff_len",
    "max_prompt_length",
    "max_response_length",
    "batch_size",
    "eval_batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "learning_rate",
    "warmup_ratio",
    "weight_decay",
    "eval_step",
    "logging_steps",
    "logging_nan_inf_filter",
    "save_total_limit",
    "max_steps",
    "max_train_samples",
    "max_validation_samples",
    "load_in_4bit",
    "gradient_checkpointing",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "preference_micro_batch_size",
    "cache_reference_logps",
    "rank_loss",
    "lambda_rank",
    "rank_temperature",
    "lambda_sequence_nll",
    "slate_mass_scope",
    "slate_mass_valid_set",
    "slate_mass_mode",
    "lambda_slate_mass",
    "slate_mass_budget",
    "slate_mass_budget_rule",
    "slate_mass_dual_lr",
    "slate_mass_dual_max",
    "slate_mass_calibration_provenance",
    "candidate_forward_mode",
    "candidate_batch_layout",
    "full_slate_diagnostics",
    "effective_adapter_config",
    "dropout_override",
    "determinism_probe",
    "slate_validation",
    "sequence_score_definition",
    "rank_mass_identity",
    "max_grad_norm",
    "lr_scheduler_type",
    "optimizer_name",
    "effective_global_batch_size",
    "checkpoint_selection",
    "selected_checkpoint_step",
    "selected_checkpoint_reason",
    "final_v2_state",
    "final_v2_state_sha256",
    "resume_history",
    "runtime_provenance",
    "training_implementation_provenance",
    "training_input_snapshot",
)

_SIGNATURE_EXCLUDED_FIELDS = {
    "seed",
    "run_name",
    "output_dir",
    "wandb_project",
    "selected_checkpoint_step",
    "selected_checkpoint_reason",
    "final_v2_state",
    "final_v2_state_sha256",
    "resume_history",
}

_CONTENT_HASH_MEMORY_CACHE: Dict[Tuple[str, int, int, int, int, int], str] = {}

_SFT_REQUIRED_CONFIG_FIELDS = {
    "seed",
    "run_name",
    "model_name",
    "artifact_dir",
    "output_dir",
    "resume_adapter",
    "batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "learning_rate",
    "eval_step",
    "logging_steps",
    "logging_nan_inf_filter",
    "save_total_limit",
    "cutoff_len",
    "max_prompt_length",
    "max_response_length",
    "max_train_samples",
    "max_validation_samples",
    "load_in_4bit",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
}

_PREFERENCE_REQUIRED_CONFIG_FIELDS = {
    "seed",
    "run_name",
    "model_name",
    "sft_adapter",
    "artifact_dir",
    "output_dir",
    "neg_num",
    "beta",
    "lambda_nll",
    "lambda_floor",
    "floor_margin",
    "lambda_support",
    "support_source",
    "support_prefix_mode",
    "support_ooc_only",
    "support_reduction",
    "max_support_prefixes",
    "support_warmup_steps",
    "sample_max_new_tokens",
    "sample_temperature",
    "sample_top_p",
    "sample_do_sample",
    "cutoff_len",
    "max_prompt_length",
    "max_response_length",
    "batch_size",
    "eval_batch_size",
    "gradient_accumulation_steps",
    "num_train_epochs",
    "learning_rate",
    "warmup_ratio",
    "weight_decay",
    "eval_step",
    "logging_steps",
    "logging_nan_inf_filter",
    "save_total_limit",
    "max_steps",
    "max_train_samples",
    "max_validation_samples",
    "load_in_4bit",
    "gradient_checkpointing",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "preference_micro_batch_size",
    "cache_reference_logps",
}

_V2_REQUIRED_CONFIG_FIELDS = {
    "objective_schema_version",
    "training_entrypoint",
    "method_family",
    "preference_neg_num",
    "rank_neg_num",
    "slate_size",
    "support_valid_set",
    "support_catalog_scope",
    "support_catalog_provenance",
    "rank_loss",
    "lambda_rank",
    "rank_temperature",
    "lambda_sequence_nll",
    "slate_mass_scope",
    "slate_mass_valid_set",
    "slate_mass_mode",
    "lambda_slate_mass",
    "slate_mass_budget",
    "slate_mass_budget_rule",
    "slate_mass_dual_lr",
    "slate_mass_dual_max",
    "slate_mass_calibration_provenance",
    "candidate_forward_mode",
    "candidate_batch_layout",
    "full_slate_diagnostics",
    "effective_adapter_config",
    "dropout_override",
    "determinism_probe",
    "slate_validation",
    "sequence_score_definition",
    "rank_mass_identity",
    "max_grad_norm",
    "lr_scheduler_type",
    "optimizer_name",
    "effective_global_batch_size",
    "checkpoint_selection",
    "selected_checkpoint_step",
    "selected_checkpoint_reason",
    "final_v2_state",
    "final_v2_state_sha256",
    "resume_history",
}

_V2_VARIABLE_REQUIRED_CONFIG_FIELDS = {
    "min_slate_size",
    "slate_cardinality_mode",
    "slate_derivation_schema_version",
    "rank_candidate_source",
    "rank_candidate_order",
    "preference_negative_source",
    "slate_size_min",
    "slate_size_max",
    "rank_neg_num_min",
    "rank_neg_num_max",
    "slate_size_distribution",
    "slate_padding_strategy",
}

_PREFERENCE_OBJECTIVE_FIELDS = {
    "neg_num",
    "lambda_nll",
    "lambda_floor",
    "floor_margin",
    "lambda_support",
    "support_source",
    "support_prefix_mode",
    "support_ooc_only",
    "support_reduction",
    "support_valid_set",
    "support_catalog_scope",
    "support_catalog_provenance",
    "max_support_prefixes",
    "support_warmup_steps",
    "sample_max_new_tokens",
    "sample_temperature",
    "sample_top_p",
    "sample_top_k",
    "sample_do_sample",
    "method_family",
    "preference_neg_num",
    "rank_neg_num",
    "slate_size",
    "min_slate_size",
    "slate_cardinality_mode",
    "slate_derivation_schema_version",
    "rank_candidate_source",
    "rank_candidate_order",
    "preference_negative_source",
    "slate_size_min",
    "slate_size_max",
    "rank_neg_num_min",
    "rank_neg_num_max",
    "slate_size_distribution",
    "slate_padding_strategy",
    "rank_loss",
    "lambda_rank",
    "rank_temperature",
    "rank_mass_identity",
    "lambda_sequence_nll",
    "slate_mass_scope",
    "slate_mass_valid_set",
    "slate_mass_mode",
    "lambda_slate_mass",
    "slate_mass_budget",
    "slate_mass_budget_rule",
    "slate_mass_dual_lr",
    "slate_mass_dual_max",
    "slate_mass_calibration_provenance",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _cached_content_sha256(path: Path) -> str:
    """Hash a large immutable checkpoint file, reusing a stat-validated cache."""

    stat = path.stat()
    memory_key = (
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        stat.st_ino,
        stat.st_dev,
    )
    if memory_key in _CONTENT_HASH_MEMORY_CACHE:
        return _CONTENT_HASH_MEMORY_CACHE[memory_key]
    cache_root = Path(
        os.environ.get(
            "DEHALL_HASH_CACHE_DIR",
            str(Path.home() / ".cache" / "dehallucination_sdpo" / "sha256"),
        )
    ).expanduser()
    cache_path = cache_root / f"{hashlib.sha256(str(path.resolve()).encode()).hexdigest()}.json"
    try:
        cached = _read_json_object(cache_path) if cache_path.is_file() else {}
    except (OSError, ValueError, json.JSONDecodeError):
        cached = {}
    if (
        cached.get("resolved_path") == str(path.resolve())
        and int(cached.get("size_bytes", -1)) == stat.st_size
        and int(cached.get("mtime_ns", -1)) == stat.st_mtime_ns
        and int(cached.get("ctime_ns", -1)) == stat.st_ctime_ns
        and int(cached.get("inode", -1)) == stat.st_ino
        and int(cached.get("device", -1)) == stat.st_dev
        and re.fullmatch(r"[0-9a-f]{64}", str(cached.get("sha256", "")))
    ):
        digest = str(cached["sha256"])
        _CONTENT_HASH_MEMORY_CACHE[memory_key] = digest
        return digest
    digest = sha256_file(path)
    post_stat = path.stat()
    post_key = (
        str(path.resolve()),
        post_stat.st_size,
        post_stat.st_mtime_ns,
        post_stat.st_ctime_ns,
        post_stat.st_ino,
        post_stat.st_dev,
    )
    if post_key != memory_key:
        raise RuntimeError(f"Checkpoint weight changed while hashing: {path}")
    _CONTENT_HASH_MEMORY_CACHE[memory_key] = digest
    payload = {
        "resolved_path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "inode": stat.st_ino,
        "device": stat.st_dev,
        "sha256": digest,
    }
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".json.in_progress")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(cache_path)
    except OSError:
        # A read-only cache location only loses the speed-up; never integrity.
        pass
    return digest


def catalog_scope_from_manifest(manifest: Mapping[str, Any]) -> str:
    """Return a short, aggregation-safe catalog scope label.

    New artifacts write ``catalog_scope`` explicitly.  The text fallback keeps
    already-materialized artifacts usable without confusing the legacy
    observed-title union with an authoritative item vocabulary.
    """

    explicit = str(manifest.get("catalog_scope", "")).strip()
    if explicit:
        normalized = re.sub(r"[^a-z0-9]+", "_", explicit.casefold()).strip("_")
        if not normalized:
            raise ValueError(f"Invalid catalog_scope in manifest: {explicit!r}")
        return normalized
    definition = str(manifest.get("catalog_definition", "")).casefold()
    if "observed" in definition and "union" in definition:
        return "observed_union"
    if "authoritative" in definition:
        return "authoritative"
    # Rebuilt datasets use item_vocab.json as their declared vocabulary.  Older
    # manifests predate catalog_scope/catalog_definition but retain this source.
    source = str(manifest.get("catalog_source", "")).casefold()
    if source.endswith("item_vocab.json"):
        return "authoritative"
    return "unspecified"


def peft_adapter_provenance(raw: str, role: str) -> Dict[str, Any] | None:
    """Hash the small PEFT config/weight files without loading the model."""

    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists():
        return {
            "role": role,
            "source": "model_hub_identifier",
            "identifier": raw,
            "content_sha256": None,
        }
    resolved = path.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    files = []
    config = resolved / "adapter_config.json"
    if config.is_file():
        files.append(config)
    files.extend(
        file for file in sorted(resolved.glob("adapter_model*")) if file.is_file()
    )
    v2_state = resolved / "dehall_v2_state.json"
    if v2_state.is_file():
        files.append(v2_state)
    if not files:
        raise ValueError(f"No PEFT adapter config/weights found in {resolved}")
    entries = [
        {
            "name": file.name,
            "size_bytes": file.stat().st_size,
            "sha256": sha256_file(file),
        }
        for file in files
    ]
    combined = hashlib.sha256(
        json.dumps(entries, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    config_value = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(config_value, dict):
        raise ValueError(f"{config} must contain a JSON object")
    return {
        "role": role,
        "source": "local_peft_adapter",
        "resolved_path": str(resolved),
        "content_sha256": combined,
        "base_model_name_or_path": config_value.get("base_model_name_or_path"),
        "files": entries,
    }


def base_model_provenance(raw: str) -> Dict[str, Any]:
    """Content-hash a local base model, including every checkpoint weight shard."""

    path = Path(raw).expanduser()
    if not path.exists():
        return {
            "source": "model_hub_identifier_unverified",
            "identifier": raw,
            "resolved_path": None,
            "identity_sha256": None,
            "files": [],
        }
    resolved = path.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    names = (
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
    )
    files = [resolved / name for name in names if (resolved / name).is_file()]
    weight_patterns = (
        "*.safetensors",
        "pytorch_model*.bin",
        "consolidated*.pth",
        "tf_model*.h5",
        "flax_model*.msgpack",
    )
    weight_files = sorted(
        {
            file
            for pattern in weight_patterns
            for file in resolved.glob(pattern)
            if file.is_file()
        }
    )
    if not weight_files:
        # Tiny tokenizer-only fixtures are useful in unit tests, but a directory
        # that declares a shard index must never pass without the referenced weights.
        if any((resolved / name).is_file() for name in (
            "model.safetensors.index.json", "pytorch_model.bin.index.json"
        )):
            raise ValueError(f"Local base model has a weight index but no weight files: {resolved}")
    files.extend(file for file in weight_files if file not in files)
    if not (resolved / "config.json").is_file():
        raise ValueError(f"Local base model is missing config.json: {resolved}")
    entries = [
        {
            "name": file.name,
            "size_bytes": file.stat().st_size,
            "sha256": (
                _cached_content_sha256(file)
                if file in weight_files
                else sha256_file(file)
            ),
        }
        for file in files
    ]
    combined = hashlib.sha256(
        json.dumps(entries, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "source": "local_model_content_sha256",
        "identifier": raw,
        "resolved_path": str(resolved),
        "identity_sha256": combined,
        "files": entries,
        "n_weight_files_hashed": len(weight_files),
        "weight_content_hashed": bool(weight_files),
        "weight_note": "all discovered local checkpoint weight files are SHA-256 hashed",
    }


def _read_json_object(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _normalized_path_or_identifier(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    return str(path.resolve()) if path.exists() else text


def training_config_family(config: Mapping[str, Any]) -> str:
    if "neg_num" in config or str(config.get("sft_adapter", "")).strip():
        return "preference"
    return "continued_sft" if str(config.get("resume_adapter", "")).strip() else "sft"


def required_training_config_fields(config: Mapping[str, Any]) -> List[str]:
    if training_config_family(config) == "preference":
        required = set(_PREFERENCE_REQUIRED_CONFIG_FIELDS)
        if int(config.get("objective_schema_version", 1)) == 2:
            required.update(_V2_REQUIRED_CONFIG_FIELDS)
            if config.get("slate_cardinality_mode") == (
                "per_example_full_prompt_slate"
            ):
                required.update(_V2_VARIABLE_REQUIRED_CONFIG_FIELDS)
    else:
        required = set(_SFT_REQUIRED_CONFIG_FIELDS)
    return sorted(key for key in required if key not in config)


def v2_method_family(config: Mapping[str, Any]) -> str:
    """Derive an unambiguous v2 method label from the active objectives."""

    preference_k = int(config.get("preference_neg_num", config.get("neg_num", 0)))
    slate_size = int(config.get("slate_size", 0))
    support_source = str(config.get("support_source", "none"))
    preference_name = "dpo" if preference_k == 1 else "sdpo"
    if support_source == "on_policy":
        base = f"dehall_{preference_name}"
    elif support_source == "chosen_static":
        base = f"static_support_{preference_name}"
    elif support_source == "none":
        base = preference_name
    else:
        raise ValueError(f"Invalid v2 support_source: {support_source!r}")
    parts = ["v2", base, f"k{preference_k}"]
    variable_full_slate = config.get("slate_cardinality_mode") == (
        "per_example_full_prompt_slate"
    )
    if float(config.get("lambda_nll", 0.0)) > 0:
        parts.append("token_nll")
    if float(config.get("lambda_sequence_nll", 0.0)) > 0:
        parts.append("sequence_nll")
    if float(config.get("lambda_floor", 0.0)) > 0:
        parts.append("ref_floor")
    if float(config.get("lambda_rank", 0.0)) > 0:
        parts.append("lpr_full_slate" if variable_full_slate else f"lpr{slate_size}")
    mass_mode = str(config.get("slate_mass_mode", "none"))
    if mass_mode != "none":
        parts.append(
            f"{mass_mode}_mass_full_slate"
            if variable_full_slate
            else f"{mass_mode}_mass{slate_size}"
        )
    if len(parts) == 3:
        parts.append("compute_matched")
    return "_".join(parts)


def validate_training_config_values(config: Mapping[str, Any]) -> None:
    """Reject incomplete, non-finite, or semantically impossible run configs."""

    missing = required_training_config_fields(config)
    if missing:
        raise ValueError(f"Training config is missing required fields: {missing}")
    family = training_config_family(config)

    required_text = ["run_name", "model_name", "artifact_dir", "output_dir"]
    if family == "preference":
        required_text.append("sft_adapter")
    for field in required_text:
        if not isinstance(config.get(field), str) or not str(config[field]).strip():
            raise ValueError(f"Training config field {field!r} must be a non-empty string")

    def finite_number(field: str) -> float:
        value = config.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Training config field {field!r} must be numeric")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"Training config field {field!r} must be finite")
        return converted

    def integer(field: str) -> int:
        value = config.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Training config field {field!r} must be an integer")
        return int(value)

    for field in ("seed", "batch_size", "gradient_accumulation_steps"):
        integer(field)
    positive_numbers = (
        "batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "learning_rate",
        "eval_step",
        "logging_steps",
        "save_total_limit",
        "cutoff_len",
        "max_prompt_length",
        "max_response_length",
        "lora_r",
        "lora_alpha",
    )
    for field in positive_numbers:
        if finite_number(field) <= 0:
            raise ValueError(f"Training config field {field!r} must be positive")
    for field in (
        "logging_steps",
        "save_total_limit",
        "cutoff_len",
        "max_prompt_length",
        "max_response_length",
        "max_train_samples",
        "max_validation_samples",
        "lora_r",
        "lora_alpha",
    ):
        integer(field)
    if integer("max_train_samples") < 0 or integer("max_validation_samples") < 0:
        raise ValueError("Training sample limits must be non-negative; zero means all")
    if finite_number("lora_dropout") < 0 or finite_number("lora_dropout") >= 1:
        raise ValueError("Training config lora_dropout must be in [0, 1)")
    if integer("max_prompt_length") + integer("max_response_length") > integer(
        "cutoff_len"
    ):
        raise ValueError("Training prompt and response budgets exceed cutoff_len")
    for field in ("logging_nan_inf_filter", "load_in_4bit"):
        if not isinstance(config.get(field), bool):
            raise ValueError(f"Training config field {field!r} must be boolean")
    if "runtime_provenance" in config and (
        not isinstance(config.get("runtime_provenance"), dict)
        or not config.get("runtime_provenance")
    ):
        raise ValueError("runtime_provenance must be a non-empty object when present")
    implementation = config.get("training_implementation_provenance")
    if implementation is not None and (
        not isinstance(implementation, dict)
        or not isinstance(implementation.get("files"), list)
        or not implementation.get("files")
        or implementation.get("content_sha256")
        != sha256_json(implementation.get("files"))
    ):
        raise ValueError(
            "Training config requires a self-consistent training_implementation_provenance"
        )

    if family != "preference":
        return
    for field in (
        "neg_num",
        "eval_batch_size",
        "max_support_prefixes",
        "support_warmup_steps",
        "sample_max_new_tokens",
        "max_steps",
        "preference_micro_batch_size",
    ):
        integer(field)
    for field in ("neg_num", "eval_batch_size", "sample_max_new_tokens", "preference_micro_batch_size"):
        if integer(field) <= 0:
            raise ValueError(f"Training config field {field!r} must be positive")
    if integer("max_support_prefixes") < 0 or integer("support_warmup_steps") < 0:
        raise ValueError("Support prefix/warmup limits must be non-negative")
    if integer("max_steps") == 0 or integer("max_steps") < -1:
        raise ValueError("Training config max_steps must be -1 or positive")
    for field in (
        "beta",
        "lambda_nll",
        "lambda_floor",
        "floor_margin",
        "lambda_support",
        "sample_temperature",
        "sample_top_p",
        "warmup_ratio",
        "weight_decay",
    ):
        finite_number(field)
    if finite_number("beta") <= 0 or finite_number("sample_temperature") <= 0:
        raise ValueError("beta and sample_temperature must be positive")
    if min(
        finite_number("lambda_nll"),
        finite_number("lambda_floor"),
        finite_number("lambda_support"),
    ) < 0:
        raise ValueError("Preference regularization weights must be non-negative")
    if not 0 < finite_number("sample_top_p") <= 1:
        raise ValueError("sample_top_p must be in (0, 1]")
    # Optional for archived runs: absent/None preserves the model's historical
    # generation default; explicit zero disables top-k filtering.
    if config.get("sample_top_k") is not None and integer("sample_top_k") < 0:
        raise ValueError("sample_top_k must be a non-negative integer or None")
    if not 0 <= finite_number("warmup_ratio") <= 1 or finite_number(
        "weight_decay"
    ) < 0:
        raise ValueError("warmup_ratio must be in [0,1] and weight_decay non-negative")
    enum_values = {
        "support_source": {"none", "chosen_static", "on_policy"},
        "support_prefix_mode": {"all_alive", "first_exit"},
        "support_reduction": {"trajectory_sum", "prefix_mean"},
    }
    for field, allowed in enum_values.items():
        if config.get(field) not in allowed:
            raise ValueError(
                f"Training config field {field!r} must be one of {sorted(allowed)}"
            )
    for field in (
        "support_ooc_only",
        "sample_do_sample",
        "gradient_checkpointing",
        "cache_reference_logps",
    ):
        if not isinstance(config.get(field), bool):
            raise ValueError(f"Training config field {field!r} must be boolean")
    lambda_support = finite_number("lambda_support")
    support_source = str(config["support_source"])
    if (lambda_support > 0) != (support_source != "none"):
        raise ValueError(
            "lambda_support and support_source are inconsistent in training config"
        )
    if config["support_ooc_only"] and support_source != "on_policy":
        raise ValueError("support_ooc_only requires support_source=on_policy")

    schema = int(config.get("objective_schema_version", 1))
    if schema == 1:
        return
    if schema != 2:
        raise ValueError(f"Unsupported objective_schema_version: {schema}")
    if config.get("training_entrypoint") != "scripts/train_v2.py":
        raise ValueError("V2 training_entrypoint must be scripts/train_v2.py")
    for field in ("preference_neg_num", "rank_neg_num", "slate_size"):
        integer(field)
    preference_k = integer("preference_neg_num")
    rank_k = integer("rank_neg_num")
    slate_size = integer("slate_size")
    if preference_k <= 0 or rank_k <= 0 or slate_size < 2:
        raise ValueError("V2 preference/rank/slate sizes must be positive")
    if integer("neg_num") != preference_k:
        raise ValueError("V2 neg_num must equal preference_neg_num")
    if preference_k > rank_k or rank_k != slate_size - 1:
        raise ValueError(
            "V2 requires preference_neg_num <= rank_neg_num == slate_size - 1"
        )
    cardinality_mode = str(config.get("slate_cardinality_mode", "fixed_global"))
    variable_distribution: Mapping[str, Any] | None = None
    observed_slate_sizes: set[int] = set()
    if cardinality_mode not in {"fixed_global", "per_example_full_prompt_slate"}:
        raise ValueError("Invalid V2 slate_cardinality_mode")
    if cardinality_mode == "per_example_full_prompt_slate":
        if integer("slate_derivation_schema_version") != 1:
            raise ValueError("Unsupported V2 slate derivation schema")
        if config.get("rank_candidate_source") != (
            "frozen_prompt_candidates_minus_chosen"
        ) or config.get("rank_candidate_order") != (
            "frozen_negative_pool_then_remaining_frozen_candidate_order"
        ):
            raise ValueError("V2 full-slate rank source/order provenance is invalid")
        if config.get("preference_negative_source") != (
            "frozen_negative_pool_prefix_k"
        ):
            raise ValueError("V2 preference negative provenance is invalid")
        if config.get("slate_padding_strategy") != (
            "chosen_copy_in_capacity_slot_masked_from_all_objectives"
        ):
            raise ValueError("V2 masked-capacity padding provenance is invalid")
        configured_minimum = integer("min_slate_size")
        slate_min = integer("slate_size_min")
        slate_max = integer("slate_size_max")
        rank_min = integer("rank_neg_num_min")
        rank_max = integer("rank_neg_num_max")
        if not 2 <= configured_minimum <= slate_min <= slate_max <= slate_size:
            raise ValueError("V2 observed slate-size range is inconsistent with capacity")
        if rank_min != slate_min - 1 or rank_max != slate_max - 1:
            raise ValueError("V2 rank-negative range must track actual slate sizes")
        if preference_k > rank_min:
            raise ValueError("V2 preference K exceeds a real per-example negative set")
        variable_distribution = config.get("slate_size_distribution")
        if not isinstance(variable_distribution, Mapping) or set(
            variable_distribution
        ) != {"train", "validation"}:
            raise ValueError("V2 slate-size distribution must bind train and validation")
        for split_name in ("train", "validation"):
            split_distribution = variable_distribution.get(split_name)
            if not isinstance(split_distribution, Mapping) or not split_distribution:
                raise ValueError(f"V2 {split_name} slate-size distribution is empty")
            for raw_size, raw_count in split_distribution.items():
                if not re.fullmatch(r"[1-9][0-9]*", str(raw_size)):
                    raise ValueError("V2 slate-size distribution keys must be integers")
                size = int(raw_size)
                if (
                    isinstance(raw_count, bool)
                    or not isinstance(raw_count, int)
                    or raw_count <= 0
                    or not slate_min <= size <= slate_max
                ):
                    raise ValueError("V2 slate-size distribution contains invalid counts")
                observed_slate_sizes.add(size)
        if min(observed_slate_sizes) != slate_min or max(observed_slate_sizes) != slate_max:
            raise ValueError("V2 slate-size range and distribution disagree")
        micro_batch = integer("preference_micro_batch_size")
        if (
            micro_batch < slate_size
            or micro_batch % slate_size != 0
            or micro_batch % (preference_k + 1) != 0
        ):
            raise ValueError("V2 coherent response micro-batching is inconsistent")
    if config.get("support_valid_set") not in {
        "artifact_catalog",
        "external_ex_ante_catalog",
    } or not str(config.get("support_catalog_scope", "")).strip():
        raise ValueError("V2 support valid-set provenance is missing")
    support_catalog = config.get("support_catalog_provenance")
    if (
        not isinstance(support_catalog, Mapping)
        or support_catalog.get("origin") != config.get("support_valid_set")
        or support_catalog.get("scope") != config.get("support_catalog_scope")
        or not re.fullmatch(r"[0-9a-f]{64}", str(support_catalog.get("sha256", "")))
        or int(support_catalog.get("size", 0)) <= 0
    ):
        raise ValueError("V2 support catalog provenance is incomplete or inconsistent")
    if config.get("support_source") != "none" and support_catalog.get(
        "origin"
    ) == "external_ex_ante_catalog" and support_catalog.get(
        "authoritative_ex_ante"
    ) is not True:
        raise ValueError("External on-policy support catalogs must be authoritative ex ante")
    if config.get("slate_mass_valid_set") != "prompt_slate":
        raise ValueError("V2 exact mass must use the current prompt slate")
    for field in (
        "lambda_rank",
        "rank_temperature",
        "lambda_sequence_nll",
        "lambda_slate_mass",
        "slate_mass_budget",
        "slate_mass_dual_lr",
        "slate_mass_dual_max",
    ):
        finite_number(field)
    if min(
        finite_number("lambda_rank"),
        finite_number("lambda_sequence_nll"),
        finite_number("lambda_slate_mass"),
        finite_number("slate_mass_budget"),
    ) < 0:
        raise ValueError("V2 loss weights and mass budget must be non-negative")
    if finite_number("rank_temperature") <= 0:
        raise ValueError("rank_temperature must be positive")
    if finite_number("slate_mass_dual_lr") <= 0 or finite_number(
        "slate_mass_dual_max"
    ) <= 0:
        raise ValueError("V2 dual learning rate and maximum must be positive")
    rank_loss = str(config.get("rank_loss"))
    lambda_rank = finite_number("lambda_rank")
    if rank_loss not in {"none", "policy_listnet"} or (
        (lambda_rank > 0) != (rank_loss == "policy_listnet")
    ):
        raise ValueError("rank_loss and lambda_rank are inconsistent")
    mass_mode = str(config.get("slate_mass_mode"))
    mass_scope = str(config.get("slate_mass_scope"))
    mass_weight = finite_number("lambda_slate_mass")
    mass_budget_rule = str(config.get("slate_mass_budget_rule"))
    if mass_mode not in {"none", "fixed", "dual"}:
        raise ValueError("Invalid slate_mass_mode")
    if mass_budget_rule not in {
        "not_applicable",
        "fixed_nats",
        "preserve_sft_validation_mean",
    }:
        raise ValueError("Invalid slate_mass_budget_rule")
    if mass_mode == "none" and (mass_scope != "none" or mass_weight != 0):
        raise ValueError("slate_mass_mode=none requires scope=none and zero weight")
    if mass_mode == "fixed" and (
        mass_scope != "current_slate" or mass_weight <= 0
    ):
        raise ValueError("Fixed exact mass requires current_slate and positive weight")
    if mass_mode == "dual" and mass_scope != "current_slate":
        raise ValueError("Dual exact mass requires current_slate scope")
    if mass_mode == "dual" and mass_budget_rule == "not_applicable":
        raise ValueError("Dual exact mass requires a prespecified budget rule")
    if mass_mode != "dual" and mass_budget_rule != "not_applicable":
        raise ValueError("Only dual exact mass may specify a budget rule")
    if mass_weight > finite_number("slate_mass_dual_max"):
        raise ValueError("Initial/fixed mass weight exceeds slate_mass_dual_max")
    calibration = config.get("slate_mass_calibration_provenance")
    if mass_mode == "dual":
        calibration_shape_valid = True
        if cardinality_mode == "per_example_full_prompt_slate":
            assert variable_distribution is not None
            validation_distribution = variable_distribution["validation"]
            validation_sizes = sorted(int(value) for value in validation_distribution)
            calibration_shape_valid = (
                isinstance(calibration, Mapping)
                and calibration.get("slate_cardinality_mode")
                == "per_example_full_prompt_slate"
                and int(calibration.get("min_slate_size", -1))
                == min(validation_sizes)
                and int(calibration.get("max_slate_size", -1))
                == max(validation_sizes)
                and calibration.get("slate_size_distribution")
                == validation_distribution
                and int(calibration.get("score_batch_size", -1)) == slate_size
                and calibration.get("score_batch_size_semantics")
                == "maximum_prompt_slate_width"
                and calibration.get("prompt_slate_padding")
                == "chosen_copy_to_fixed_capacity_discarded_after_forward"
            )
        else:
            calibration_shape_valid = (
                int(calibration.get("slate_size", -1)) == slate_size
                and int(calibration.get("score_batch_size", -1)) == slate_size
            ) if isinstance(calibration, Mapping) else False
        calibration_hash_fields = (
            "calibration_json_sha256",
            "candidate_scores_jsonl_sha256",
            "ranking_metrics_json_sha256",
            "policy_adapter_sha256",
            "training_artifact_content_sha256",
        )
        snapshot = config.get("training_input_snapshot")
        snapshot_adapters = (
            snapshot.get("input_adapters")
            if isinstance(snapshot, Mapping)
            else None
        )
        snapshot_sft = (
            snapshot_adapters.get("sft_adapter")
            if isinstance(snapshot_adapters, Mapping)
            else None
        )
        calibration_input_binding_valid = (
            isinstance(snapshot, Mapping)
            and isinstance(snapshot_sft, Mapping)
            and isinstance(calibration, Mapping)
            and calibration.get("policy_adapter_sha256")
            == snapshot_sft.get("adapter_content_sha256")
            and calibration.get("training_artifact_content_sha256")
            == snapshot.get("training_artifact_content_sha256")
        )
        expected_calibration_examples = (
            sum(
                int(value)
                for value in variable_distribution["validation"].values()
            )
            if variable_distribution is not None
            else int(
                config.get("slate_validation", {}).get(
                    "validation_examples", -1
                )
            )
        )
        if (
            not isinstance(calibration, Mapping)
            or not calibration_shape_valid
            or float(calibration.get("selected_budget_nats", -1.0))
            != finite_number("slate_mass_budget")
            or calibration.get("budget_selection_rule") != mass_budget_rule
            or calibration.get("split") != "validation"
            or calibration.get("score_batching") != "prompt_slate"
            or not all(
                re.fullmatch(r"[0-9a-f]{64}", str(calibration.get(field, "")))
                for field in calibration_hash_fields
            )
            or int(calibration.get("n_validation_examples", 0))
            != expected_calibration_examples
            or not calibration_input_binding_valid
            or bool(calibration.get("load_in_4bit")) != bool(
                config.get("load_in_4bit")
            )
            or not math.isfinite(
                float(calibration.get("sft_validation_mean_mass_nll_nats", -1.0))
            )
            or float(calibration.get("sft_validation_mean_mass_nll_nats", -1.0))
            < 0
        ):
            raise ValueError("Dual mass mode lacks a bound SFT validation calibration")
        if mass_budget_rule == "preserve_sft_validation_mean" and not math.isclose(
            float(calibration["selected_budget_nats"]),
            float(calibration["sft_validation_mean_mass_nll_nats"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "preserve_sft_validation_mean calibration does not match its "
                "recorded SFT validation mean"
            )
    elif calibration is not None:
        raise ValueError("Only dual mass mode may carry calibration provenance")
    if config.get("candidate_forward_mode") != "zero_dropout":
        raise ValueError("Formal v2 runs require candidate_forward_mode=zero_dropout")
    if config.get("candidate_batch_layout") != "example_major_complete_response_set":
        raise ValueError("Formal v2 runs require complete per-prompt response batching")
    if config.get("full_slate_diagnostics") is not True:
        raise ValueError("Formal v2 controls require full_slate_diagnostics=true")
    effective = config.get("effective_adapter_config")
    if not isinstance(effective, Mapping) or not {
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "source",
    }.issubset(effective):
        raise ValueError("effective_adapter_config is incomplete")
    override = config.get("dropout_override")
    if not isinstance(override, Mapping) or override.get("mode") != "zero_all_torch_dropout":
        raise ValueError("V2 run must record the zero-dropout override")
    probe = config.get("determinism_probe")
    if not isinstance(probe, Mapping) or probe.get("passed") is not True:
        raise ValueError("V2 deterministic candidate-scoring probe did not pass")
    if cardinality_mode == "per_example_full_prompt_slate" and set(
        int(value) for value in probe.get("probe_slate_sizes", [])
    ) != observed_slate_sizes:
        raise ValueError("V2 deterministic probe did not cover every slate cardinality")
    validation = config.get("slate_validation")
    if (
        not isinstance(validation, Mapping)
        or int(validation.get("slate_size", -1)) != slate_size
        or int(validation.get("n_examples", -1)) <= 0
    ):
        raise ValueError("V2 full-slate validation summary is missing or inconsistent")
    if cardinality_mode == "per_example_full_prompt_slate":
        assert variable_distribution is not None
        train_count = sum(int(value) for value in variable_distribution["train"].values())
        validation_count = sum(
            int(value) for value in variable_distribution["validation"].values()
        )
        if (
            validation.get("slate_size_distribution") != variable_distribution
            or int(validation.get("train_examples", -1)) != train_count
            or int(validation.get("validation_examples", -1)) != validation_count
            or int(validation.get("n_examples", -1)) != train_count + validation_count
            or int(validation.get("slate_size_min", -1)) != integer("slate_size_min")
            or int(validation.get("slate_size_max", -1)) != integer("slate_size_max")
        ):
            raise ValueError("V2 full-slate validation/distribution provenance disagrees")
        effective_distribution = validation.get(
            "effective_slate_size_distribution"
        )
        if not isinstance(effective_distribution, Mapping) or set(
            effective_distribution
        ) != {"train", "validation"}:
            raise ValueError("V2 effective slate-size distribution is missing")
        for split_name, limit_field in (
            ("train", "max_train_samples"),
            ("validation", "max_validation_samples"),
        ):
            full_split = variable_distribution[split_name]
            effective_split = effective_distribution.get(split_name)
            if not isinstance(effective_split, Mapping) or not effective_split:
                raise ValueError(
                    f"V2 effective {split_name} slate-size distribution is empty"
                )
            for raw_size, raw_count in effective_split.items():
                if (
                    not isinstance(raw_size, str)
                    or not re.fullmatch(r"[1-9][0-9]*", raw_size)
                    or raw_size not in full_split
                    or isinstance(raw_count, bool)
                    or not isinstance(raw_count, int)
                    or raw_count <= 0
                    or raw_count > int(full_split[raw_size])
                ):
                    raise ValueError(
                        f"V2 effective {split_name} distribution is invalid"
                    )
            full_count = sum(int(value) for value in full_split.values())
            limit = integer(limit_field)
            expected_count = min(full_count, limit) if limit else full_count
            if sum(int(value) for value in effective_split.values()) != expected_count:
                raise ValueError(
                    f"V2 effective {split_name} count disagrees with {limit_field}"
                )
            if limit == 0 and effective_split != full_split:
                raise ValueError(
                    f"Formal full-split {split_name} distribution changed"
                )
        for counter in (
            "duplicate_surface_slates",
            "duplicate_token_event_slates",
            "truncated_responses",
            "chosen_occurrence_violations",
            "preference_pool_violations",
            "masked_padding_violations",
        ):
            if int(validation.get(counter, -1)) != 0:
                raise ValueError(f"V2 slate validation counter is nonzero: {counter}")
    score_definition = config.get("sequence_score_definition")
    required_score = {
        "response_only": True,
        "includes_eos": True,
        "length_normalized": False,
        "reference_relative": False,
    }
    if not isinstance(score_definition, Mapping) or any(
        score_definition.get(key) != value for key, value in required_score.items()
    ):
        raise ValueError("V2 score must be raw policy response total log-prob with EOS")
    identity_expected = (
        "equal_weight_tau1_rank_plus_mass_equals_scaled_chosen_sequence_nll"
        if finite_number("rank_temperature") == 1.0
        and mass_mode == "fixed"
        and finite_number("lambda_rank") == mass_weight
        and mass_weight > 0
        else "not_equal_weight_fixed_tau1_identity"
    )
    if config.get("rank_mass_identity") != identity_expected:
        raise ValueError("V2 rank/mass algebraic identity label is inconsistent")
    if config.get("checkpoint_selection") != "final":
        raise ValueError("Formal v2 runs require prespecified final checkpoint selection")
    if integer("selected_checkpoint_step") < 0 or not str(
        config.get("selected_checkpoint_reason", "")
    ).strip():
        raise ValueError("V2 selected checkpoint metadata is invalid")
    if finite_number("max_grad_norm") <= 0:
        raise ValueError("V2 max_grad_norm must be positive")
    if not str(config.get("lr_scheduler_type", "")).strip() or not str(
        config.get("optimizer_name", "")
    ).strip():
        raise ValueError("V2 optimizer and scheduler must be recorded")
    if integer("effective_global_batch_size") <= 0:
        raise ValueError("V2 effective_global_batch_size must be positive")
    final_state = config.get("final_v2_state")
    if not isinstance(final_state, Mapping) or config.get(
        "final_v2_state_sha256"
    ) != sha256_json(final_state):
        raise ValueError("V2 final state payload/hash is missing or inconsistent")
    if int(final_state.get("trainer_global_step", -1)) != integer(
        "selected_checkpoint_step"
    ):
        raise ValueError("V2 final state and selected checkpoint step disagree")
    if not isinstance(config.get("resume_history"), list):
        raise ValueError("V2 resume_history must be a list")
    expected_family = v2_method_family(config)
    if config.get("method_family") != expected_family:
        raise ValueError(
            f"V2 method_family mismatch: {config.get('method_family')!r} != {expected_family!r}"
        )


def training_control_config(
    experiment_config: Mapping[str, Any],
    *,
    base_model_identity_sha256: str,
    artifact_content_sha256: str,
) -> Dict[str, Any]:
    """Canonical non-objective controls for comparing preference-learning arms."""

    control = {
        key: value
        for key, value in experiment_config.items()
        if key not in _PREFERENCE_OBJECTIVE_FIELDS
        and key not in {"missing_required_fields", "training_implementation_status"}
    }
    control["base_model_identity_sha256"] = base_model_identity_sha256
    control["training_artifact_content_sha256"] = artifact_content_sha256
    return control


def experimental_training_config(
    config: Mapping[str, Any],
    input_adapter_provenance: Mapping[str, Any] | None = None,
    *,
    base_model_identity_sha256: str | None = None,
    artifact_content_sha256: str | None = None,
) -> Dict[str, Any]:
    """Return the seed-invariant configuration that defines one experiment arm."""

    canonical: Dict[str, Any] = {
        "training_family": training_config_family(config),
    }
    input_provenance = dict(input_adapter_provenance or {})
    for key in TRAINING_CONFIG_FIELDS:
        if key not in config or key in _SIGNATURE_EXCLUDED_FIELDS:
            continue
        value = config[key]
        if key == "sample_top_k" and value is None:
            # Keep old (missing) and explicitly inherited settings equivalent.
            continue
        if key == "model_name":
            # Local absolute paths are deployment details, not experiment-arm
            # identities.  Completed manifests supply the content identity below.
            canonical["base_model_identity_sha256"] = (
                str(base_model_identity_sha256)
                if base_model_identity_sha256
                else "not_bound_in_standalone_config"
            )
        elif key == "artifact_dir":
            canonical["training_artifact_content_sha256"] = (
                str(artifact_content_sha256)
                if artifact_content_sha256
                else "not_bound_in_standalone_config"
            )
        elif key in {"resume_adapter", "sft_adapter"}:
            # Exact input checkpoints are recorded separately in the manifest. They
            # are seed-specific experimental units and therefore must not make the
            # arm-level, seed-invariant signature differ across independent seeds.
            canonical[f"{key}_used"] = bool(str(value or "").strip())
        elif key == "trainer_resume":
            # The path is run-local; whether the arm resumed optimizer state is the
            # experiment-relevant property.
            canonical["trainer_resume_used"] = bool(str(value or "").strip())
        elif key == "training_implementation_provenance":
            canonical["training_implementation_sha256"] = value.get(
                "content_sha256"
            ) if isinstance(value, Mapping) else None
        elif key == "training_input_snapshot":
            # Exact input checkpoint hashes are experimental-unit identities,
            # propagated separately; including them would make a seed-matched arm
            # look like different hyperparameters across seeds.
            continue
        elif key == "slate_mass_budget" and str(
            config.get("slate_mass_budget_rule", "")
        ) == "preserve_sft_validation_mean":
            # The numerical target is intentionally seed-specific under this
            # preregistered relative rule.  The exact value remains in the
            # unit-level manifest, while the arm signature binds the rule.
            canonical[key] = "derived_per_seed_from_sft_validation_mean"
        elif key == "support_catalog_provenance" and isinstance(value, Mapping):
            canonical[key] = {
                nested_key: nested_value
                for nested_key, nested_value in value.items()
                if nested_key != "path"
            }
        elif key == "slate_mass_calibration_provenance" and isinstance(
            value, Mapping
        ):
            # Source hashes, the SFT policy hash, and the observed SFT mean are
            # experimental-unit evidence and necessarily change across seeds.
            # Keep the prespecified rule and scoring protocol in the arm-level
            # signature; retain all exact hashes in policy_manifest.json.
            protocol_keys = (
                "budget_selection_rule",
                "load_in_4bit",
                "n_validation_examples",
                "split",
                "slate_size",
                "min_slate_size",
                "max_slate_size",
                "slate_cardinality_mode",
                "slate_size_distribution",
                "score_definition",
                "score_batching",
                "score_batch_size",
                "score_batch_size_semantics",
                "prompt_slate_padding",
            )
            canonical[key] = {
                nested_key: value[nested_key]
                for nested_key in protocol_keys
                if nested_key in value
            }
        elif key == "determinism_probe" and isinstance(value, Mapping):
            # Observed score deltas/log masses depend on seed and hardware.
            # They remain auditable run evidence but are not hyperparameters.
            protocol_keys = (
                "passed",
                "training_mode",
                "probe_responses",
                "probe_slate_sizes",
                "probe_forward_slots",
                "micro_batch_sizes_compared",
                "absolute_repeat_tolerance",
                "cross_partition_is_diagnostic_only",
            )
            canonical[key] = {
                nested_key: value[nested_key]
                for nested_key in protocol_keys
                if nested_key in value
            }
        elif key == "effective_adapter_config" and isinstance(value, Mapping):
            # The adapter directory is seed/run-local.  Its effective LoRA
            # architecture, not its absolute source path, is the control.
            canonical[key] = {
                nested_key: nested_value
                for nested_key, nested_value in value.items()
                if nested_key not in {"source", "adapter_config_sha256"}
            }
        else:
            canonical[key] = value
    canonical["missing_required_fields"] = required_training_config_fields(config)
    return canonical


def binding_strength_from_source(source: str) -> str:
    if source == "training_completion":
        return "training_time_atomic"
    if source == "posthoc_binding_existing_run_config":
        return "posthoc_existing_run_config"
    if source == "user_attested_reconstructed_run_config":
        return "user_attested_posthoc"
    if source == "user_attested_relocated_run_config":
        return "user_attested_posthoc"
    return "unknown"


def training_implementation_provenance(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Hash the local training implementation so seed runs cannot mix code versions."""

    project = Path(__file__).resolve().parent.parent
    common = [
        project / "dehallucination_sdpo" / "data.py",
        project / "dehallucination_sdpo" / "collator.py",
        project / "dehallucination_sdpo" / "models.py",
    ]
    if (
        training_config_family(config) == "preference"
        and int(config.get("objective_schema_version", 1)) == 2
    ):
        selected = common + [
            project / "scripts" / "train_v2.py",
            project / "dehallucination_sdpo" / "trainer_v2.py",
            project / "dehallucination_sdpo" / "collator_v2.py",
            project / "dehallucination_sdpo" / "losses_v2.py",
            project / "dehallucination_sdpo" / "data_v2.py",
            project / "dehallucination_sdpo" / "models_v2.py",
            # V2 inherits the original preference and on-policy support code.
            project / "dehallucination_sdpo" / "trainer.py",
            project / "dehallucination_sdpo" / "losses.py",
            project / "dehallucination_sdpo" / "trie.py",
            project / "dehallucination_sdpo" / "logging_utils.py",
        ]
    elif training_config_family(config) == "preference":
        selected = common + [
            project / "scripts" / "train.py",
            project / "dehallucination_sdpo" / "trainer.py",
            project / "dehallucination_sdpo" / "losses.py",
            project / "dehallucination_sdpo" / "trie.py",
        ]
    else:
        selected = common + [project / "scripts" / "sft.py"]
    missing = [str(path) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Training implementation files are missing: {missing}")
    entries = [
        {
            "path_relative_to_project": str(path.relative_to(project)),
            "sha256": sha256_file(path),
        }
        for path in selected
    ]
    return {"files": entries, "content_sha256": sha256_json(entries)}


def capture_training_input_snapshot(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Content-address every immutable input before a training process starts."""

    model_name = str(config.get("model_name", "")).strip()
    artifact_dir = str(config.get("artifact_dir", "")).strip()
    if not model_name or not artifact_dir:
        raise ValueError("Training input snapshot requires model_name and artifact_dir")
    base = base_model_provenance(model_name)
    if base.get("weight_content_hashed") is not True:
        raise ValueError("Training requires a local base model with content-hashed weights")
    _, artifact_hashes = validate_training_artifact_manifest(artifact_dir)
    inputs: Dict[str, Any] = {}
    for field in ("resume_adapter", "sft_adapter"):
        raw = str(config.get(field, "")).strip()
        if not raw:
            continue
        adapter_identity = peft_adapter_provenance(raw, f"snapshot_{field}")
        training_identity = adapter_run_config_provenance(
            raw, f"snapshot_{field}_training_run"
        )
        if (
            not isinstance(adapter_identity, dict)
            or training_identity.get("checkpoint_binding_verified") is not True
        ):
            raise ValueError(
                f"Training input {field} must be a schema-v3 manifest-bound adapter"
            )
        inputs[field] = {
            "adapter_content_sha256": adapter_identity["content_sha256"],
            "training_seed": training_identity["training_seed"],
            "policy_manifest_sha256": training_identity["policy_manifest_sha256"],
            "experimental_training_signature_sha256": training_identity[
                "experimental_training_signature_sha256"
            ],
        }
    return {
        "base_model_provenance": base,
        "artifact_content_sha256": artifact_hashes,
        "training_artifact_content_sha256": sha256_json(artifact_hashes),
        "input_adapters": inputs,
    }


def write_policy_manifest(
    adapter_dir: str | Path,
    run_config_path: str | Path,
    *,
    source: str = "training_completion",
) -> Dict[str, Any]:
    """Atomically bind a completed adapter to its training config and seed."""

    adapter = Path(adapter_dir).expanduser().resolve()
    run_config = Path(run_config_path).expanduser().resolve()
    if not adapter.is_dir() or not run_config.is_file():
        raise FileNotFoundError(adapter if not adapter.is_dir() else run_config)
    config = _read_json_object(run_config)
    validate_training_config_values(config)
    if int(config.get("objective_schema_version", 1)) == 2:
        state_path = adapter / "dehall_v2_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"V2 final adapter is missing its bound state: {state_path}"
            )
        state_payload = _read_json_object(state_path)
        if state_payload != config.get("final_v2_state") or sha256_json(
            state_payload
        ) != config.get("final_v2_state_sha256"):
            raise ValueError("V2 final adapter state does not match run_config")
    if source == "training_completion" and (
        not isinstance(config.get("runtime_provenance"), dict)
        or not isinstance(config.get("training_implementation_provenance"), dict)
    ):
        raise ValueError(
            f"{run_config} lacks process-start runtime/implementation provenance"
        )
    recorded_input_snapshot = config.get("training_input_snapshot")
    if source == "training_completion" and not isinstance(
        recorded_input_snapshot, dict
    ):
        raise ValueError(
            f"{run_config} lacks the process-start training_input_snapshot"
        )
    current_input_snapshot = capture_training_input_snapshot(config)
    if isinstance(recorded_input_snapshot, dict):
        if recorded_input_snapshot != current_input_snapshot:
            raise RuntimeError(
                "Base weights, frozen artifact, or input adapter changed during training"
            )
        input_snapshot_capture = "process_start_verified_again_at_binding"
    else:
        recorded_input_snapshot = current_input_snapshot
        input_snapshot_capture = "posthoc_binding_current_state_not_historical"
    adapter_provenance = peft_adapter_provenance(str(adapter), "completed_policy_adapter")
    if not isinstance(adapter_provenance, dict):
        raise ValueError("A completed policy manifest requires a local PEFT adapter")
    model_name = str(config.get("model_name", "")).strip()
    artifact_dir = str(config.get("artifact_dir", "")).strip()
    if not model_name or not artifact_dir:
        raise ValueError(
            f"{run_config} must record model_name and artifact_dir for formal provenance"
        )
    artifact_path = Path(artifact_dir).expanduser().resolve()
    artifact_manifest = artifact_path / "manifest.json"
    artifact_payload, artifact_hashes = validate_training_artifact_manifest(
        artifact_path
    )
    input_adapter_provenance: Dict[str, Any] = {}
    for field in ("resume_adapter", "sft_adapter"):
        value = str(config.get(field, "")).strip()
        if value:
            adapter_identity = peft_adapter_provenance(
                value, f"training_input_{field}"
            )
            input_training = adapter_run_config_provenance(
                value, f"training_input_{field}_run"
            )
            if (
                not isinstance(adapter_identity, dict)
                or input_training.get("checkpoint_binding_verified") is not True
                or input_training.get("training_seed") is None
            ):
                raise ValueError(
                    f"{field} must be a local, schema-v3 manifest-bound adapter. "
                    "Bind the SFT adapter before binding or training a downstream arm."
                )
            input_adapter_provenance[field] = {
                "adapter": adapter_identity,
                "training_run": input_training,
            }
    base_provenance = base_model_provenance(model_name)
    if base_provenance.get("weight_content_hashed") is not True:
        raise ValueError(
            "Formal checkpoint binding requires a local base model with content-hashed weights"
        )
    artifact_content_sha256 = sha256_json(artifact_hashes)
    experiment_config = experimental_training_config(
        config,
        input_adapter_provenance,
        base_model_identity_sha256=str(base_provenance["identity_sha256"]),
        artifact_content_sha256=artifact_content_sha256,
    )
    recorded_implementation = config.get("training_implementation_provenance")
    if isinstance(recorded_implementation, dict):
        implementation = dict(recorded_implementation)
        implementation_status = (
            "process_start_snapshot_verified_at_completion"
            if source == "training_completion"
            else "archived_or_user_attested_posthoc"
        )
    else:
        implementation = {
            "files": [],
            "content_sha256": None,
            "capture_status": "unavailable_at_training",
        }
        implementation_status = "unavailable_at_training"
    if source == "training_completion":
        live_implementation = training_implementation_provenance(config)
        if live_implementation != implementation:
            raise RuntimeError(
                "Training source files changed after the process-start snapshot; "
                "the completed adapter cannot be bound to ambiguous implementation code"
            )
    experiment_config["training_implementation_sha256"] = implementation[
        "content_sha256"
    ]
    experiment_config["training_implementation_status"] = implementation_status
    if experiment_config["missing_required_fields"]:
        raise ValueError(
            f"{run_config} is incomplete for formal checkpoint binding: "
            f"{experiment_config['missing_required_fields']}"
        )
    family = training_config_family(config)
    if family == "preference":
        initialization_role = "sft_adapter"
    elif family == "continued_sft":
        initialization_role = "resume_adapter"
    else:
        initialization_role = "policy_itself"
    if initialization_role == "policy_itself":
        sft_initialization = {
            "role": initialization_role,
            "adapter_content_sha256": adapter_provenance["content_sha256"],
            "training_seed": int(config["seed"]),
            "policy_manifest_sha256": None,
        }
    else:
        initialization = input_adapter_provenance[initialization_role]
        sft_initialization = {
            "role": initialization_role,
            "adapter_content_sha256": initialization["adapter"]["content_sha256"],
            "training_seed": int(initialization["training_run"]["training_seed"]),
            "policy_manifest_sha256": initialization["training_run"][
                "policy_manifest_sha256"
            ],
        }
    control_config = training_control_config(
        experiment_config,
        base_model_identity_sha256=str(base_provenance["identity_sha256"]),
        artifact_content_sha256=artifact_content_sha256,
    )
    payload = {
        "policy_manifest_schema_version": 3,
        "completed": True,
        "source": source,
        "binding_strength": binding_strength_from_source(source),
        "adapter_path": str(adapter),
        "adapter_content_sha256": adapter_provenance["content_sha256"],
        "run_config_path": str(run_config),
        "run_config_sha256": sha256_file(run_config),
        "training_seed": int(config["seed"]),
        "training_config": {
            key: config[key] for key in TRAINING_CONFIG_FIELDS if key in config
        },
        "input_adapter_provenance": input_adapter_provenance,
        "experimental_training_config": experiment_config,
        "experimental_training_signature_sha256": sha256_json(experiment_config),
        "missing_required_training_config_fields": experiment_config[
            "missing_required_fields"
        ],
        "training_implementation_provenance": implementation,
        "training_implementation_status": implementation_status,
        "training_input_snapshot": recorded_input_snapshot,
        "training_input_snapshot_capture": input_snapshot_capture,
        "training_family": family,
        "sft_initialization": sft_initialization,
        "training_control_config": control_config,
        "training_control_signature_sha256": sha256_json(control_config),
        "base_model_provenance": base_provenance,
        "artifact_manifest_path": str(artifact_manifest),
        "artifact_manifest_sha256": sha256_file(artifact_manifest),
        "artifact_content_sha256": artifact_hashes,
        "training_artifact_content_sha256": artifact_content_sha256,
        "artifact_split_counts": {
            key: int(value)
            for key, value in dict(artifact_payload.get("split_counts", {})).items()
            if key in {"train", "validation", "test"}
        },
        "legacy_relocation_provenance": config.get(
            "legacy_relocation_provenance"
        ),
        "legacy_reconstruction_provenance": config.get(
            "legacy_reconstruction_provenance"
        ),
    }
    destination = adapter / POLICY_MANIFEST_NAME
    temporary = adapter / f"{POLICY_MANIFEST_NAME}.in_progress"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    return payload


def adapter_run_config_provenance(
    raw: str,
    role: str,
    explicit_run_config: str = "",
) -> Dict[str, Any]:
    """Locate and hash the training run_config associated with a local adapter."""

    result: Dict[str, Any] = {
        "role": role,
        "source": "no_adapter",
        "found": False,
        "path": None,
        "sha256": None,
        "training_seed": None,
        "run_name": None,
        "artifact_dir": None,
        "model_name": None,
        "training_config": {},
        "policy_manifest_found": False,
        "policy_manifest_path": None,
        "policy_manifest_sha256": None,
        "checkpoint_binding_verified": False,
        "base_model_provenance": None,
        "artifact_manifest_sha256": None,
        "artifact_content_sha256": None,
        "binding_source": None,
        "binding_strength": "unbound",
        "experimental_training_config": None,
        "experimental_training_signature_sha256": None,
        "missing_required_training_config_fields": None,
        "training_implementation_provenance": None,
        "training_family": None,
        "sft_initialization_adapter_sha256": None,
        "sft_initialization_training_seed": None,
        "sft_initialization_policy_manifest_sha256": None,
        "training_artifact_content_sha256": None,
        "training_control_config": None,
        "training_control_signature_sha256": None,
        "training_input_snapshot_capture": None,
        "legacy_relocation_provenance": None,
        "legacy_reconstruction_provenance": None,
    }
    if not raw:
        return result
    adapter = Path(raw).expanduser()
    if not adapter.exists():
        result["source"] = "model_hub_identifier_unverified"
        return result
    resolved = adapter.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(resolved)
    result["source"] = "local_adapter_without_run_config"
    manifest_path = resolved / POLICY_MANIFEST_NAME
    manifest = _read_json_object(manifest_path) if manifest_path.is_file() else None
    if explicit_run_config:
        explicit_path = Path(explicit_run_config).expanduser().resolve()
        if not explicit_path.is_file():
            raise FileNotFoundError(explicit_path)
        candidates: List[Path] = [explicit_path]
    else:
        candidates = []
    if manifest is not None and manifest.get("run_config_path"):
        candidates.append(Path(str(manifest["run_config_path"])).expanduser().resolve())
    candidates.extend(
        (
            resolved / "run_config.json",
            resolved.parent / "run_config.json",
            resolved / "legacy_run_config.json",
            resolved / "legacy_relocated_run_config.json",
        )
    )
    if manifest is not None and not explicit_run_config:
        recorded_config_hash = str(manifest.get("run_config_sha256") or "")
        matching_local = [
            candidate
            for candidate in candidates
            if candidate.is_file()
            and recorded_config_hash
            and sha256_file(candidate) == recorded_config_hash
        ]
        if matching_local:
            # A copied checkpoint may retain an obsolete absolute run_config_path.
            # The manifest-bound content hash, not the old path, selects the file.
            candidates = matching_local
    seen_candidates = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen_candidates:
            continue
        seen_candidates.add(candidate)
        if not candidate.is_file():
            continue
        config = _read_json_object(candidate)
        raw_seed = config.get("seed")
        if raw_seed is None:
            raise ValueError(f"{candidate} is missing the training seed")
        result.update(
            {
                "found": True,
                "source": "local_training_run_config",
                "path": str(candidate.resolve()),
                "sha256": sha256_file(candidate),
                "training_seed": int(raw_seed),
                "run_name": config.get("run_name"),
                "artifact_dir": config.get("artifact_dir"),
                "model_name": config.get("model_name"),
                "training_config": {
                    key: config[key]
                    for key in TRAINING_CONFIG_FIELDS
                    if key in config
                },
            }
        )
        if manifest is not None:
            validate_training_config_values(config)
            adapter_provenance = peft_adapter_provenance(
                str(resolved), "manifest_bound_policy_adapter"
            )
            failures = []
            if int(manifest.get("policy_manifest_schema_version", 0) or 0) != 3:
                failures.append("unsupported policy_manifest_schema_version")
            if manifest.get("completed") is not True:
                failures.append("manifest is not completed")
            if manifest.get("adapter_content_sha256") != adapter_provenance.get(
                "content_sha256"
            ):
                failures.append("adapter content hash mismatch")
            if manifest.get("run_config_sha256") != result["sha256"]:
                failures.append("run_config hash mismatch")
            if manifest.get("legacy_relocation_provenance") != config.get(
                "legacy_relocation_provenance"
            ):
                failures.append("legacy relocation provenance mismatch")
            if manifest.get("legacy_reconstruction_provenance") != config.get(
                "legacy_reconstruction_provenance"
            ):
                failures.append("legacy reconstruction provenance mismatch")
            if int(manifest.get("training_seed", -1)) != int(result["training_seed"]):
                failures.append("training seed mismatch")
            experiment_config = manifest.get("experimental_training_config")
            if not isinstance(experiment_config, dict):
                failures.append("experimental training config missing")
            elif manifest.get("experimental_training_signature_sha256") != sha256_json(
                experiment_config
            ):
                failures.append("experimental training signature mismatch")
            expected_experiment_config = experimental_training_config(
                config,
                manifest.get("input_adapter_provenance"),
                base_model_identity_sha256=str(
                    (manifest.get("base_model_provenance") or {}).get(
                        "identity_sha256", ""
                    )
                ),
                artifact_content_sha256=str(
                    manifest.get("training_artifact_content_sha256") or ""
                ),
            )
            expected_experiment_config["training_implementation_sha256"] = (
                (manifest.get("training_implementation_provenance") or {}).get(
                    "content_sha256"
                )
            )
            expected_experiment_config["training_implementation_status"] = (
                manifest.get("training_implementation_status")
            )
            if experiment_config != expected_experiment_config:
                failures.append("experimental training config/run_config mismatch")
            manifest_source = str(manifest.get("source", ""))
            expected_strength = binding_strength_from_source(manifest_source)
            if manifest.get("binding_strength") != expected_strength:
                failures.append("binding strength/source mismatch")
            implementation = manifest.get("training_implementation_provenance")
            implementation_status = manifest.get("training_implementation_status")
            unknown_implementation = (
                implementation_status == "unavailable_at_training"
                and implementation
                == {
                    "files": [],
                    "content_sha256": None,
                    "capture_status": "unavailable_at_training",
                }
            )
            verified_implementation = (
                implementation_status
                in {
                    "process_start_snapshot_verified_at_completion",
                    "archived_or_user_attested_posthoc",
                }
                and isinstance(implementation, dict)
                and isinstance(implementation.get("files"), list)
                and bool(implementation.get("files"))
                and implementation.get("content_sha256")
                == sha256_json(implementation.get("files"))
            )
            if (
                not (unknown_implementation or verified_implementation)
                or not isinstance(experiment_config, dict)
                or experiment_config.get("training_implementation_sha256")
                != implementation.get("content_sha256")
                or experiment_config.get("training_implementation_status")
                != implementation_status
            ):
                failures.append("training implementation provenance mismatch")
            artifact_content = manifest.get("artifact_content_sha256")
            artifact_canonical = manifest.get("training_artifact_content_sha256")
            if (
                not isinstance(artifact_content, dict)
                or artifact_canonical != sha256_json(artifact_content)
            ):
                failures.append("training artifact canonical content hash mismatch")
            sft_initialization = manifest.get("sft_initialization")
            if (
                not isinstance(sft_initialization, dict)
                or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(sft_initialization.get("adapter_content_sha256", "")),
                )
                or isinstance(sft_initialization.get("training_seed"), bool)
                or not isinstance(sft_initialization.get("training_seed"), int)
            ):
                failures.append("SFT initialization identity is missing or invalid")
            control_config = manifest.get("training_control_config")
            base_identity = (manifest.get("base_model_provenance") or {}).get(
                "identity_sha256"
            )
            expected_control = (
                training_control_config(
                    experiment_config,
                    base_model_identity_sha256=str(base_identity),
                    artifact_content_sha256=str(artifact_canonical),
                )
                if isinstance(experiment_config, dict)
                else None
            )
            if (
                not isinstance(control_config, dict)
                or control_config != expected_control
                or manifest.get("training_control_signature_sha256")
                != sha256_json(control_config)
            ):
                failures.append("training control signature mismatch")
            expected_family = training_config_family(config)
            if manifest.get("training_family") != expected_family:
                failures.append("training family mismatch")
            input_snapshot = manifest.get("training_input_snapshot")
            snapshot_capture = manifest.get("training_input_snapshot_capture")
            if not isinstance(input_snapshot, dict) or snapshot_capture not in {
                "process_start_verified_again_at_binding",
                "posthoc_binding_current_state_not_historical",
            }:
                failures.append("training input snapshot provenance missing")
            elif (
                input_snapshot.get("training_artifact_content_sha256")
                != artifact_canonical
                or (input_snapshot.get("base_model_provenance") or {}).get(
                    "identity_sha256"
                )
                != base_identity
            ):
                failures.append("training input snapshot/manifest identity mismatch")
            if isinstance(config.get("training_input_snapshot"), dict) and (
                config.get("training_input_snapshot") != input_snapshot
                or snapshot_capture != "process_start_verified_again_at_binding"
            ):
                failures.append("process-start training input snapshot mismatch")
            if isinstance(input_snapshot, dict) and isinstance(
                sft_initialization, dict
            ):
                if expected_family == "sft":
                    if (
                        sft_initialization.get("role") != "policy_itself"
                        or sft_initialization.get("adapter_content_sha256")
                        != adapter_provenance.get("content_sha256")
                        or int(sft_initialization.get("training_seed", -1))
                        != int(result["training_seed"])
                    ):
                        failures.append("SFT self-initialization identity mismatch")
                else:
                    initialization_field = (
                        "sft_adapter"
                        if expected_family == "preference"
                        else "resume_adapter"
                    )
                    snap_input = (input_snapshot.get("input_adapters") or {}).get(
                        initialization_field
                    )
                    if (
                        not isinstance(snap_input, dict)
                        or sft_initialization.get("role") != initialization_field
                        or sft_initialization.get("adapter_content_sha256")
                        != snap_input.get("adapter_content_sha256")
                        or int(sft_initialization.get("training_seed", -1))
                        != int(snap_input.get("training_seed", -2))
                        or sft_initialization.get("policy_manifest_sha256")
                        != snap_input.get("policy_manifest_sha256")
                    ):
                        failures.append(
                            "Downstream SFT initialization/input snapshot mismatch"
                        )
            if failures:
                raise ValueError(
                    f"Invalid checkpoint binding {manifest_path}: {', '.join(failures)}"
                )
            result.update(
                {
                    "source": "manifest_bound_training_run_config",
                    "policy_manifest_found": True,
                    "policy_manifest_path": str(manifest_path),
                    "policy_manifest_sha256": sha256_file(manifest_path),
                    "checkpoint_binding_verified": True,
                    "binding_source": manifest_source,
                    "binding_strength": expected_strength,
                    "base_model_provenance": manifest.get("base_model_provenance"),
                    "artifact_manifest_sha256": manifest.get(
                        "artifact_manifest_sha256"
                    ),
                    "artifact_content_sha256": manifest.get(
                        "artifact_content_sha256"
                    ),
                    "experimental_training_config": experiment_config,
                    "experimental_training_signature_sha256": manifest.get(
                        "experimental_training_signature_sha256"
                    ),
                    "missing_required_training_config_fields": manifest.get(
                        "missing_required_training_config_fields"
                    ),
                    "training_implementation_provenance": implementation,
                    "training_implementation_status": implementation_status,
                    "training_family": expected_family,
                    "sft_initialization_adapter_sha256": sft_initialization.get(
                        "adapter_content_sha256"
                    ),
                    "sft_initialization_training_seed": sft_initialization.get(
                        "training_seed"
                    ),
                    "sft_initialization_policy_manifest_sha256": sft_initialization.get(
                        "policy_manifest_sha256"
                    ),
                    "training_artifact_content_sha256": artifact_canonical,
                    "training_control_config": control_config,
                    "training_control_signature_sha256": manifest.get(
                        "training_control_signature_sha256"
                    ),
                    "training_input_snapshot_capture": snapshot_capture,
                    "legacy_relocation_provenance": manifest.get(
                        "legacy_relocation_provenance"
                    ),
                    "legacy_reconstruction_provenance": manifest.get(
                        "legacy_reconstruction_provenance"
                    ),
                }
            )
        return result
    if explicit_run_config:
        raise FileNotFoundError(Path(explicit_run_config).expanduser().resolve())
    return result


def validate_artifact_manifest(
    artifact_dir: str | Path,
    split: str,
    *,
    full_split_count: int | None = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Verify a frozen artifact against the hashes/count in its manifest."""

    artifact = Path(artifact_dir).expanduser().resolve()
    split_path_value = artifact / f"{split}.jsonl"
    catalog_path = artifact / "catalog.json"
    manifest_path = artifact / "manifest.json"
    for path in (split_path_value, catalog_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must contain a JSON object")
    expected = manifest.get("artifact_sha256")
    if not isinstance(expected, dict):
        raise ValueError(f"{manifest_path} is missing artifact_sha256")
    hashes = {
        "split": sha256_file(split_path_value),
        "catalog": sha256_file(catalog_path),
        "manifest": sha256_file(manifest_path),
    }
    for key, actual in ((split, hashes["split"]), ("catalog", hashes["catalog"])):
        recorded = str(expected.get(key, "")).strip()
        if not recorded:
            raise ValueError(f"{manifest_path}: artifact_sha256[{key!r}] is missing")
        if recorded != actual:
            raise ValueError(
                f"Frozen artifact hash mismatch for {key}: manifest={recorded}, actual={actual}"
            )
    if full_split_count is not None:
        counts = manifest.get("split_counts")
        if not isinstance(counts, dict):
            raise ValueError(f"{manifest_path} is missing split_counts")
        recorded_count = counts.get(split)
        if recorded_count is None or int(recorded_count) != int(full_split_count):
            raise ValueError(
                f"Frozen artifact count mismatch for {split}: "
                f"manifest={recorded_count}, actual={full_split_count}"
            )
    return manifest, hashes


def validate_training_artifact_manifest(
    artifact_dir: str | Path,
    *,
    full_split_counts: Mapping[str, int] | None = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Verify the exact train/validation/catalog content consumed by training."""

    manifests: List[Dict[str, Any]] = []
    split_hashes: Dict[str, str] = {}
    shared_catalog_hash = ""
    shared_manifest_hash = ""
    for split in ("train", "validation"):
        count = (
            full_split_counts.get(split)
            if full_split_counts is not None and split in full_split_counts
            else len(read_records(Path(artifact_dir) / f"{split}.jsonl"))
        )
        manifest, hashes = validate_artifact_manifest(
            artifact_dir, split, full_split_count=count
        )
        manifests.append(manifest)
        split_hashes[split] = hashes["split"]
        if shared_catalog_hash and shared_catalog_hash != hashes["catalog"]:
            raise RuntimeError("Catalog changed while validating training artifacts")
        if shared_manifest_hash and shared_manifest_hash != hashes["manifest"]:
            raise RuntimeError("Manifest changed while validating training artifacts")
        shared_catalog_hash = hashes["catalog"]
        shared_manifest_hash = hashes["manifest"]
    test_path = Path(artifact_dir).expanduser().resolve() / "test.jsonl"
    declared_hashes = manifests[0].get("artifact_sha256", {})
    declared_counts = manifests[0].get("split_counts", {})
    test_triplet = (
        test_path.is_file(),
        isinstance(declared_hashes, dict) and bool(declared_hashes.get("test")),
        isinstance(declared_counts, dict) and declared_counts.get("test") is not None,
    )
    if any(test_triplet) and not all(test_triplet):
        raise ValueError(
            "Frozen test split must be present as one complete triplet: test.jsonl, "
            "artifact_sha256.test, and split_counts.test"
        )
    if all(test_triplet):
        test_count = (
            full_split_counts.get("test")
            if full_split_counts is not None and "test" in full_split_counts
            else len(read_records(test_path))
        )
        test_manifest, test_hashes = validate_artifact_manifest(
            artifact_dir, "test", full_split_count=test_count
        )
        if test_manifest != manifests[0]:
            raise RuntimeError("Manifest changed while validating test artifact")
        split_hashes["test"] = test_hashes["split"]
    if manifests[0] != manifests[1]:
        raise RuntimeError("Manifest changed while validating training artifacts")
    split_hashes["catalog"] = shared_catalog_hash
    split_hashes["manifest"] = shared_manifest_hash
    return manifests[0], split_hashes


def stable_int(text: str, seed: int) -> int:
    raw = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big")


def normalize_history(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if x is not None and str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in value.split("::") if x.strip()]
    return [str(value).strip()]


def normalize_items(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            value = parsed if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            value = [value]
    return [str(x).strip() for x in value if x is not None and str(x).strip()]


class PromptRenderer:
    """Select one template deterministically and preserve one trailing space."""

    def __init__(self, prompt_path: str | Path, seed: int = 1958) -> None:
        self.path = Path(prompt_path).expanduser().resolve()
        self.templates = [
            line.strip()
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.templates:
            raise ValueError(f"No prompt templates in {self.path}")
        self.seed = int(seed)

    def __call__(
        self,
        history: Sequence[str],
        candidates: Sequence[str],
        stable_key: str,
    ) -> str:
        template = self.templates[stable_int(stable_key, self.seed) % len(self.templates)]
        template = re.sub(
            r"\b(?:10|20)\b(?=\s+(?:movie|book|restaurant|band|artist|album|music|product|item|candidate|option))",
            str(len(candidates)),
            template,
            flags=re.IGNORECASE,
        )
        text = template.replace("[HistoryHere]", ", ".join(history))
        text = text.replace("[CansHere]", ", ".join(candidates))
        return text.rstrip() + " "


def resolve_dataset_dir(dataset: str, new_data_root: str, data_dir: str = "") -> Path:
    if data_dir:
        directory = Path(data_dir).expanduser().resolve()
    else:
        if dataset not in NEW_DATASET_SUBDIRS:
            raise ValueError(f"Unknown rebuilt dataset: {dataset}")
        directory = Path(new_data_root).expanduser().resolve() / NEW_DATASET_SUBDIRS[dataset]
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return directory


def split_path(directory: Path, split: str) -> Path:
    names = {
        "train": ["train.json", "train.jsonl"],
        "validation": ["valid.json", "valid.jsonl", "vali.json", "vali.jsonl"],
        "test": ["test.json", "test.jsonl"],
    }[split]
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {split} under {directory}; checked {names}")


def read_records(path: str | Path) -> List[Dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        rows = []
        with source.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{source}:{line_number} is not an object")
                rows.append(row)
        return rows
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{source} must contain a JSON list of objects")
    return value


def write_jsonl(rows: Iterable[Dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_catalog(path: str | Path) -> List[str]:
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() == ".json":
        value = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            value = value.get("titles", value.get("items", value.get("catalog")))
        if not isinstance(value, list):
            raise ValueError(f"Cannot find a title list in {source}")
        items = [str(x) for x in value]
    else:
        items = [line for line in source.read_text(encoding="utf-8").splitlines()]
    return sorted({item.strip() for item in items if item.strip()})


def materialize_split(
    raw_rows: Sequence[Dict[str, Any]],
    split: str,
    renderer: PromptRenderer,
    max_negatives: int,
    seed: int,
) -> List[Dict[str, Any]]:
    output = []
    for index, raw in enumerate(raw_rows):
        history = normalize_history(raw.get("historyList"))
        candidates = normalize_items(raw.get("itemList"))
        chosen = str(raw.get("trueSelection", "")).strip()
        if not chosen or chosen not in candidates:
            raise ValueError(f"{split}[{index}]: chosen is missing from candidates: {chosen!r}")
        if len(candidates) != len(set(candidates)):
            raise ValueError(f"{split}[{index}]: duplicate candidate titles")
        negatives = [item for item in candidates if item != chosen]
        if split != "test" and len(negatives) < max_negatives:
            raise ValueError(
                f"{split}[{index}] has {len(negatives)} negatives, needs {max_negatives}"
            )
        # Match SFT_noise_ratio.py exactly so SFT and every preference arm see
        # the same template even when prompt_path contains multiple templates.
        prompt_key = f"{raw.get('userId', '')}|{history}|{candidates}"
        negative_key = json.dumps(
            {
                "split": split,
                "index": index,
                "user": str(raw.get("userId", "")),
                "history": history,
                "candidates": candidates,
                "chosen": chosen,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        rng = random.Random(stable_int(negative_key, seed))
        rng.shuffle(negatives)
        row: Dict[str, Any] = {
            "id": f"{split}-{index:08d}",
            "user_id": str(raw.get("userId", "")),
            "prompt": renderer(history, candidates, prompt_key),
            "chosen": chosen,
            "candidates": candidates,
        }
        if split != "test":
            row["negative_pool"] = negatives[:max_negatives]
        output.append(row)
    return output


def preference_view(rows: Sequence[Dict[str, Any]], neg_num: int) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        pool = row.get("negative_pool", [])
        if len(pool) < neg_num:
            raise ValueError(f"{row.get('id')} has only {len(pool)} materialized negatives")
        converted = {
            "id": row["id"],
            "prompt": row["prompt"],
            "chosen": row["chosen"],
        }
        for index, rejected in enumerate(pool[:neg_num], 1):
            converted[f"rejected{index}"] = rejected
        output.append(converted)
    return output
