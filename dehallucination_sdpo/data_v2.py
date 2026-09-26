"""Fail-fast data preparation for the independent DeHall-SDPO v2 path."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from collections import Counter
from typing import Any, Dict, Mapping, Sequence

from .data import catalog_scope_from_manifest, load_catalog, sha256_file


def load_effective_adapter_config(adapter_path: str | Path) -> Dict[str, Any]:
    """Read the LoRA configuration that is actually loaded from the SFT adapter."""

    path = Path(adapter_path).expanduser().resolve() / "adapter_config.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    required = ("r", "lora_alpha", "lora_dropout")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"{path} is missing LoRA fields: {missing}")
    raw_targets = payload.get("target_modules", [])
    if isinstance(raw_targets, str):
        targets = [raw_targets]
    elif isinstance(raw_targets, (list, tuple, set)):
        targets = [str(value) for value in raw_targets]
    else:
        raise ValueError(f"Invalid target_modules in {path}: {raw_targets!r}")
    result = {
        "r": int(payload["r"]),
        "lora_alpha": float(payload["lora_alpha"]),
        "lora_dropout": float(payload["lora_dropout"]),
        "target_modules": sorted(targets),
        "peft_type": str(payload.get("peft_type", "")),
        "adapter_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": str(path),
    }
    if result["r"] <= 0 or result["lora_alpha"] <= 0:
        raise ValueError(f"Invalid LoRA r/alpha in {path}")
    if not 0 <= result["lora_dropout"] < 1:
        raise ValueError(f"Invalid LoRA dropout in {path}")
    return result


def resolve_support_catalog(
    *,
    support_catalog_path: str,
    support_catalog_scope: str,
    artifact_dir: str | Path,
    artifact_manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], Dict[str, Any]]:
    """Load and content-bind the trie catalog, proving slate coverage."""

    artifact = Path(artifact_dir).expanduser().resolve()
    artifact_catalog = (artifact / "catalog.json").resolve()
    if support_catalog_path:
        source = Path(support_catalog_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"support_catalog_path: {source}")
        if not str(support_catalog_scope).strip():
            raise ValueError(
                "An external support_catalog_path requires --support_catalog_scope"
            )
        origin = "external_ex_ante_catalog"
        scope = str(support_catalog_scope).strip()
    else:
        if str(support_catalog_scope).strip():
            raise ValueError(
                "--support_catalog_scope cannot be set without --support_catalog_path"
            )
        source = artifact_catalog
        origin = "artifact_catalog"
        scope = catalog_scope_from_manifest(artifact_manifest)
    catalog = load_catalog(source)
    catalog_set = set(catalog)
    missing: list[tuple[str, str]] = []
    for row in rows:
        for title in row.get("candidates", []):
            value = str(title)
            if value not in catalog_set:
                missing.append((str(row.get("id", "")), value))
                if len(missing) == 3:
                    break
        if len(missing) == 3:
            break
    if missing:
        raise ValueError(
            "Training/validation candidates are absent from the support catalog; "
            f"first={missing}"
        )
    provenance = {
        "origin": origin,
        "path": str(source),
        "sha256": sha256_file(source),
        "size": len(catalog),
        "scope": scope,
        "authoritative_ex_ante": scope == "authoritative_ex_ante",
    }
    return catalog, provenance


def validate_mass_calibration(
    calibration_path: str | Path,
    *,
    slate_size: int,
    min_slate_size: int | None = None,
    expected_slate_size_distribution: Mapping[str, int] | None = None,
    selected_budget_nats: float,
    budget_selection_rule: str,
    sft_adapter_sha256: str,
    training_artifact_content_sha256: str,
    load_in_4bit: bool,
) -> Dict[str, Any]:
    """Bind a dual budget to coherent SFT-validation ranking scores."""

    path = Path(calibration_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"slate_mass_calibration_json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    def canonical_distribution(value: Any, label: str) -> Dict[str, int]:
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"{label} lacks a slate-size distribution")
        normalized: Dict[str, int] = {}
        for raw_size, raw_count in value.items():
            if (
                not isinstance(raw_size, str)
                or not raw_size.isdigit()
                or raw_size.startswith("0")
                or raw_size != str(int(raw_size))
                or isinstance(raw_count, bool)
                or not isinstance(raw_count, int)
                or raw_count <= 0
            ):
                raise ValueError(f"{label} slate-size distribution is invalid")
            normalized[raw_size] = raw_count
        return normalized

    normalized_distribution = canonical_distribution(
        payload.get("slate_size_distribution"), "Mass calibration"
    )
    expected_distribution = (
        canonical_distribution(
            expected_slate_size_distribution, "Expected validation"
        )
        if expected_slate_size_distribution is not None
        else normalized_distribution
    )
    if normalized_distribution != expected_distribution:
        raise ValueError(
            "Mass calibration validation slate-size distribution does not match "
            "the frozen training artifact"
        )
    observed_sizes = sorted(int(value) for value in normalized_distribution)
    expected_min_slate_size = min(observed_sizes)
    expected_max_slate_size = max(observed_sizes)
    if min_slate_size is None:
        min_slate_size = expected_min_slate_size
    if (
        payload.get("coherent_prompt_slate_scoring_verified") is not True
        or payload.get("split") != "validation"
        or int(payload.get("slate_size", -1)) != int(slate_size)
        or int(payload.get("max_slate_size", -1)) != expected_max_slate_size
        or int(payload.get("min_slate_size", -1)) != expected_min_slate_size
        or int(min_slate_size) != expected_min_slate_size
        or payload.get("slate_cardinality_mode")
        != "per_example_full_prompt_slate"
    ):
        raise ValueError(
            "Dual mass calibration must be coherent prompt-slate validation scoring"
        )
    if budget_selection_rule not in {
        "fixed_nats",
        "preserve_sft_validation_mean",
    }:
        raise ValueError(f"Invalid slate-mass budget rule: {budget_selection_rule}")
    raw_mean_mass_nll = payload.get("mean_mass_nll_nats")
    raw_n_examples = payload.get("n_examples")
    if (
        isinstance(raw_mean_mass_nll, bool)
        or not isinstance(raw_mean_mass_nll, (int, float))
        or isinstance(raw_n_examples, bool)
        or not isinstance(raw_n_examples, int)
    ):
        raise ValueError("Mass calibration contains invalid counts or loss types")
    mean_mass_nll = float(raw_mean_mass_nll)
    if (
        not math.isfinite(float(selected_budget_nats))
        or float(selected_budget_nats) < 0
        or not math.isfinite(mean_mass_nll)
        or mean_mass_nll < 0
        or raw_n_examples <= 0
    ):
        raise ValueError("Mass calibration contains invalid counts, loss, or budget")
    if budget_selection_rule == "preserve_sft_validation_mean" and not math.isclose(
        float(selected_budget_nats), mean_mass_nll, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            "preserve_sft_validation_mean requires slate_mass_budget to equal "
            f"the bound SFT validation mean ({mean_mass_nll:.17g})"
        )
    if payload.get("policy_adapter_sha256") != sft_adapter_sha256:
        raise ValueError("Mass calibration was not computed from this SFT adapter")
    if (
        payload.get("training_artifact_content_sha256")
        != training_artifact_content_sha256
    ):
        raise ValueError("Mass calibration used a different frozen artifact")
    if not isinstance(payload.get("load_in_4bit"), bool) or bool(
        payload.get("load_in_4bit")
    ) != bool(load_in_4bit):
        raise ValueError(
            "Mass calibration and v2 training must use the same 4-bit policy setting"
        )
    source = payload.get("calibration_source")
    if not isinstance(source, Mapping):
        raise ValueError("Mass calibration source provenance is missing")
    source_paths: Dict[str, Path] = {}
    for path_key, hash_key in (
        ("candidate_scores_jsonl", "candidate_scores_jsonl_sha256"),
        ("ranking_metrics_json", "ranking_metrics_json_sha256"),
    ):
        source_path = Path(str(source.get(path_key, ""))).expanduser().resolve()
        expected = str(source.get(hash_key, ""))
        if not source_path.is_file() or sha256_file(source_path) != expected:
            raise ValueError(
                f"Mass calibration source changed or is missing: {source_path}"
            )
        source_paths[path_key] = source_path

    metrics = json.loads(
        source_paths["ranking_metrics_json"].read_text(encoding="utf-8")
    )
    if not isinstance(metrics, Mapping):
        raise ValueError("Mass calibration ranking metrics is not a JSON object")
    scoring = metrics.get("scoring_parameters")
    metrics_distribution = canonical_distribution(
        metrics.get("candidate_size_distribution"), "Ranking metrics"
    )
    metrics_n_examples = metrics.get("n_examples")
    metrics_dataset = metrics.get("dataset")
    if (
        not isinstance(scoring, Mapping)
        or isinstance(metrics_n_examples, bool)
        or not isinstance(metrics_n_examples, int)
        or metrics_n_examples <= 0
        or not isinstance(metrics_dataset, str)
        or not metrics_dataset.strip()
        or source.get("scoring_parameters") != scoring
        or metrics.get("result_family") != "candidate_ranking"
        or metrics.get("protocol") != "candidate_ranking"
        or metrics.get("split") != "validation"
        or metrics.get("formal_evaluation_eligible") is not True
        or metrics.get("policy_adapter_sha256") != sft_adapter_sha256
        or metrics.get("training_artifact_content_sha256")
        != training_artifact_content_sha256
        or metrics_distribution != normalized_distribution
        or not isinstance(scoring.get("load_in_4bit"), bool)
        or scoring.get("load_in_4bit") != bool(load_in_4bit)
        or scoring.get("score")
        != "response_total_logp_including_eos_without_length_normalization"
        or scoring.get("score_batching") != "prompt_slate"
        or scoring.get("score_batch_size_semantics")
        != "maximum_prompt_slate_width"
        or scoring.get("prompt_slate_padding")
        != "chosen_copy_to_fixed_capacity_discarded_after_forward"
        or int(scoring.get("score_batch_size", -1)) != int(slate_size)
    ):
        raise ValueError("Mass calibration scoring provenance is inconsistent")
    output_integrity = metrics.get("output_integrity")
    if (
        not isinstance(output_integrity, Mapping)
        or output_integrity.get("candidate_scores_jsonl_sha256")
        != source["candidate_scores_jsonl_sha256"]
    ):
        raise ValueError("Mass calibration metrics does not bind candidate scores")

    recomputed_distribution: Counter[int] = Counter()
    recomputed_losses: list[float] = []
    seen_ids: set[str] = set()
    with source_paths["candidate_scores_jsonl"].open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            record = json.loads(raw)
            if not isinstance(record, Mapping):
                raise ValueError(f"Candidate score line {line_number} is not an object")
            raw_example_id = record.get("id")
            example_id = (
                raw_example_id.strip()
                if isinstance(raw_example_id, str)
                else ""
            )
            if not example_id or example_id in seen_ids:
                raise ValueError("Mass calibration candidate IDs are empty or duplicated")
            seen_ids.add(example_id)
            candidates = record.get("candidate_scores")
            if not isinstance(candidates, list) or len(candidates) not in observed_sizes:
                raise ValueError(f"{example_id}: invalid calibration candidate count")
            if any(not isinstance(item, Mapping) for item in candidates):
                raise ValueError(f"{example_id}: invalid calibration candidate record")
            raw_titles = [item.get("title") for item in candidates]
            if any(not isinstance(title, str) for title in raw_titles):
                raise ValueError(f"{example_id}: invalid calibration candidate titles")
            titles = [title for title in raw_titles if isinstance(title, str)]
            if any(not title for title in titles) or len(set(titles)) != len(titles):
                raise ValueError(f"{example_id}: invalid calibration candidate titles")
            raw_scores = [
                item.get("policy_logp_sum_including_eos") for item in candidates
            ]
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in raw_scores
            ):
                raise ValueError(f"{example_id}: invalid calibration sequence score")
            scores = [float(value) for value in raw_scores]
            if not all(math.isfinite(value) and value <= 1e-5 for value in scores):
                raise ValueError(f"{example_id}: invalid calibration sequence score")
            maximum = max(scores)
            log_mass = maximum + math.log(
                sum(math.exp(value - maximum) for value in scores)
            )
            if log_mass > 1e-5:
                raise ValueError(f"{example_id}: calibration slate mass exceeds one")
            recomputed_losses.append(-min(0.0, log_mass))
            recomputed_distribution[len(candidates)] += 1
    recomputed_distribution_json = {
        str(size): recomputed_distribution[size]
        for size in sorted(recomputed_distribution)
    }
    recomputed_count = len(recomputed_losses)
    recomputed_mean = (
        sum(recomputed_losses) / recomputed_count if recomputed_count else float("nan")
    )
    if (
        recomputed_distribution_json != normalized_distribution
        or recomputed_count != int(payload.get("n_examples", -1))
        or recomputed_count != metrics_n_examples
        or not math.isclose(recomputed_mean, mean_mass_nll, rel_tol=0.0, abs_tol=1e-12)
        or payload.get("dataset") != metrics_dataset
    ):
        raise ValueError(
            "Mass calibration summary was not reproduced from its bound candidate scores"
        )
    return {
        "calibration_json_path": str(path),
        "calibration_json_sha256": sha256_file(path),
        "candidate_scores_jsonl_sha256": source["candidate_scores_jsonl_sha256"],
        "ranking_metrics_json_sha256": source["ranking_metrics_json_sha256"],
        "policy_adapter_sha256": sft_adapter_sha256,
        "training_artifact_content_sha256": training_artifact_content_sha256,
        "load_in_4bit": bool(load_in_4bit),
        "n_validation_examples": int(payload.get("n_examples", 0)),
        "sft_validation_mean_mass_nll_nats": mean_mass_nll,
        "selected_budget_nats": float(selected_budget_nats),
        "budget_selection_rule": budget_selection_rule,
        "split": "validation",
        "slate_size": int(slate_size),
        "min_slate_size": expected_min_slate_size,
        "max_slate_size": expected_max_slate_size,
        "slate_cardinality_mode": "per_example_full_prompt_slate",
        "slate_size_distribution": normalized_distribution,
        "score_definition": "raw_policy_response_total_logp_including_eos",
        "score_batching": "prompt_slate",
        "score_batch_size": int(scoring.get("score_batch_size")),
        "score_batch_size_semantics": scoring.get(
            "score_batch_size_semantics", "fixed_prompt_slate_width"
        ),
        "prompt_slate_padding": scoring.get("prompt_slate_padding"),
    }


def _validated_slate(
    row: Mapping[str, Any],
    *,
    slate_size: int,
    min_slate_size: int,
    rank_neg_num: int,
    preference_neg_num: int,
) -> tuple[str, list[str], list[str], list[str]]:
    example_id = str(row.get("id", "<missing-id>"))
    candidates = [str(value).strip() for value in row.get("candidates", [])]
    chosen = str(row.get("chosen", "")).strip()
    pool = [str(value).strip() for value in row.get("negative_pool", [])]
    if not min_slate_size <= len(candidates) <= slate_size:
        raise ValueError(
            f"{example_id}: expected {min_slate_size}..{slate_size} candidates, "
            f"found {len(candidates)}"
        )
    if any(not value for value in candidates) or len(set(candidates)) != len(candidates):
        raise ValueError(f"{example_id}: candidates must be non-empty and unique")
    if candidates.count(chosen) != 1:
        raise ValueError(f"{example_id}: chosen must occur exactly once in candidates")
    if len(pool) < preference_neg_num:
        raise ValueError(
            f"{example_id}: needs {preference_neg_num} frozen preference negatives, "
            f"found {len(pool)}"
        )
    if any(not value for value in pool) or len(set(pool)) != len(pool):
        raise ValueError(f"{example_id}: negative_pool is empty or duplicated")
    if chosen in pool:
        raise ValueError(f"{example_id}: chosen leaked into negative_pool")
    outside = [value for value in pool if value not in candidates]
    if outside:
        raise ValueError(
            f"{example_id}: negative_pool contains items outside candidates: {outside[:3]}"
        )

    # Preserve every frozen pool entry in its stored order, then deterministically
    # complete the ranking set from the original candidate order.  On legacy
    # max_negatives=19 artifacts this is exactly the old v2 order; on Amazon
    # Movie/CD the three frozen preference negatives stay first while the other
    # real slate negatives are recovered without changing the artifact.
    ranking_pool = list(pool)
    seen = set(ranking_pool)
    for candidate in candidates:
        if candidate != chosen and candidate not in seen:
            ranking_pool.append(candidate)
            seen.add(candidate)
    actual_rank_neg_num = len(candidates) - 1
    if len(ranking_pool) != actual_rank_neg_num or set(ranking_pool) != set(
        candidates
    ) - {chosen}:
        raise ValueError(
            f"{example_id}: derived full ranking pool does not equal candidates minus chosen"
        )
    if actual_rank_neg_num > rank_neg_num or rank_neg_num != slate_size - 1:
        raise ValueError(
            f"{example_id}: rank_neg_num must be the maximum slate capacity minus one"
        )
    preference_pool = ranking_pool[:preference_neg_num]
    if preference_pool != pool[:preference_neg_num]:
        raise AssertionError("frozen preference prefix changed during slate completion")
    return chosen, candidates, ranking_pool, preference_pool


def preference_rank_view(
    rows: Sequence[Mapping[str, Any]],
    *,
    preference_neg_num: int,
    rank_neg_num: int,
    slate_size: int,
    min_slate_size: int | None = None,
) -> list[Dict[str, Any]]:
    """Expose all rank negatives while keeping preference K independently defined."""

    if preference_neg_num <= 0 or rank_neg_num <= 0:
        raise ValueError("preference_neg_num and rank_neg_num must be positive")
    if min_slate_size is None:
        min_slate_size = slate_size
    if min_slate_size < 2 or min_slate_size > slate_size:
        raise ValueError("min_slate_size must be between two and slate_size")
    if slate_size < 2 or rank_neg_num != slate_size - 1:
        raise ValueError(
            "v2 full-slate capacity requires rank_neg_num == slate_size - 1"
        )
    if preference_neg_num > rank_neg_num:
        raise ValueError("preference_neg_num cannot exceed rank_neg_num")
    output: list[Dict[str, Any]] = []
    for row in rows:
        chosen, candidates, pool, preference_pool = _validated_slate(
            row,
            slate_size=slate_size,
            min_slate_size=min_slate_size,
            rank_neg_num=rank_neg_num,
            preference_neg_num=preference_neg_num,
        )
        actual_slate_size = len(candidates)
        converted: Dict[str, Any] = {
            "id": str(row["id"]),
            "prompt": str(row["prompt"]),
            "chosen": chosen,
            "response_mask": [True] * actual_slate_size
            + [False] * (slate_size - actual_slate_size),
            "actual_slate_size": actual_slate_size,
        }
        for index, rejected in enumerate(pool, 1):
            converted[f"rejected{index}"] = rejected
        for index in range(len(pool) + 1, rank_neg_num + 1):
            converted[f"rejected{index}"] = chosen
        if [converted[f"rejected{index}"] for index in range(1, preference_neg_num + 1)] != preference_pool:
            raise AssertionError("converted preference branches changed frozen pool order")
        output.append(converted)
    return output


def validate_tokenized_full_slates(
    rows: Sequence[Mapping[str, Any]],
    tokenizer,
    *,
    slate_size: int,
    rank_neg_num: int,
    preference_neg_num: int = 3,
    min_slate_size: int | None = None,
    max_response_length: int,
) -> Dict[str, Any]:
    """Prove every full-slate event is unique, EOS-complete, and untruncated."""

    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Exact slate mass requires tokenizer.eos_token_id")
    if max_response_length <= 0:
        raise ValueError("max_response_length must be positive")
    if min_slate_size is None:
        min_slate_size = slate_size
    max_tokens = 0
    cardinalities: Counter[int] = Counter()
    for row in rows:
        chosen, candidates, _, _ = _validated_slate(
            row,
            slate_size=slate_size,
            min_slate_size=min_slate_size,
            rank_neg_num=rank_neg_num,
            preference_neg_num=preference_neg_num,
        )
        cardinalities[len(candidates)] += 1
        encoded = tokenizer(candidates, add_special_tokens=False)["input_ids"]
        if len(encoded) != len(candidates):
            raise ValueError(f"{row.get('id')}: batched tokenizer changed slate size")
        token_events = []
        for candidate, encoded_ids in zip(candidates, encoded):
            token_ids = list(encoded_ids)
            if not token_ids:
                raise ValueError(
                    f"{row.get('id')}: non-empty candidate tokenized to no lexical tokens: "
                    f"{candidate!r}"
                )
            if int(eos) in token_ids[:-1]:
                raise ValueError(
                    f"{row.get('id')}: candidate contains a non-terminal EOS: {candidate!r}"
                )
            if not token_ids or token_ids[-1] != int(eos):
                token_ids.append(int(eos))
            if len(token_ids) > max_response_length:
                raise ValueError(
                    f"{row.get('id')}: candidate would be truncated at response budget "
                    f"{max_response_length}: {candidate!r} needs {len(token_ids)} tokens"
                )
            token_events.append(tuple(int(value) for value in token_ids))
            max_tokens = max(max_tokens, len(token_ids))
        if len(set(token_events)) != len(candidates):
            raise ValueError(
                f"{row.get('id')}: distinct candidate strings collide after tokenization+EOS"
            )
        if chosen not in candidates:
            raise AssertionError("validated chosen disappeared from candidate slate")
    return {
        "n_examples": len(rows),
        "min_slate_size": min_slate_size,
        "max_slate_size": slate_size,
        "slate_size": slate_size,
        "slate_size_distribution": {
            str(size): cardinalities[size] for size in sorted(cardinalities)
        },
        "rank_negative_count_range": [
            min(cardinalities) - 1 if cardinalities else 0,
            max(cardinalities) - 1 if cardinalities else 0,
        ],
        "max_response_tokens_with_eos": max_tokens,
    }


__all__ = [
    "load_effective_adapter_config",
    "preference_rank_view",
    "resolve_support_catalog",
    "validate_mass_calibration",
    "validate_tokenized_full_slates",
]
