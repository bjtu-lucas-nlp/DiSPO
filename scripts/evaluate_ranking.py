#!/usr/bin/env python3
"""Candidate policy ranking with response sequence log-probability.

Primary score:

    sum_t log pi(candidate_t | prompt, candidate_<t)

Prompt and padding positions are masked, EOS is included, and no length
normalization is applied.  Encoding is delegated to the same
``CompletionOnlyCollator`` used by SFT and equivalent to the chosen branch of
the preference trainer.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import transformers
from transformers import set_seed

from dehallucination_sdpo.collator import CompletionOnlyCollator
from dehallucination_sdpo.data import (
    adapter_run_config_provenance,
    base_model_provenance,
    catalog_scope_from_manifest,
    load_catalog,
    peft_adapter_provenance,
    read_records,
    sha256_file,
    sha256_json,
    validate_artifact_manifest,
    validate_training_artifact_manifest,
)
from dehallucination_sdpo.evaluation import ranking_metrics_from_rank, summarize_metrics
from dehallucination_sdpo.models import load_inference_model, load_tokenizer
from dehallucination_sdpo.scoring import sequence_logps_from_batch, stable_rank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--adapter_path", default="", help="Empty evaluates the base model")
    parser.add_argument(
        "--policy_run_config",
        default="",
        help="Explicit truthful run_config path for a manifest-bound legacy adapter.",
    )
    parser.add_argument(
        "--reference_adapter_path",
        default="",
        help="Optional SFT reference; enables implicit-reward diagnostics only.",
    )
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument("--max_response_length", type=int, default=256)
    parser.add_argument(
        "--score_batch_size",
        "--batch_size",
        dest="score_batch_size",
        type=int,
        default=4,
        help="Number of prompt-candidate sequences per forward pass.",
    )
    parser.add_argument(
        "--score_batching",
        choices=["flat", "prompt_slate"],
        default="flat",
        help=(
            "prompt_slate scores one prompt's complete slate in one forward; "
            "required for coherent exact-slate-mass calibration"
        ),
    )
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--bootstrap_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--allow_smoke_subset",
        action="store_true",
        help="Permit max_samples>0 for debugging; output is paper-ineligible.",
    )
    parser.add_argument("--allow_response_truncation", action="store_true")
    parser.add_argument(
        "--allow_token_collisions",
        action="store_true",
        help=(
            "Debug/reproduction only: permit distinct candidate strings that encode to "
            "the same scored token sequence. The default is to fail because slate order "
            "would otherwise determine their tie."
        ),
    )
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _validate_local_path(label: str, raw: str) -> None:
    if not raw:
        return
    path = Path(raw).expanduser()
    if (path.is_absolute() or raw.startswith(".")) and not path.resolve().is_dir():
        raise FileNotFoundError(f"{label}: {path.resolve()}")


def _resolved_local_or_identifier(raw: str) -> str:
    if not raw:
        return ""
    path = Path(raw).expanduser()
    return str(path.resolve()) if path.exists() else raw


def _adapter_provenance(raw: str, role: str) -> Dict[str, Any] | None:
    return peft_adapter_provenance(raw, role)


def _load_policy_run_config(
    adapter_path: str,
    explicit_run_config: str = "",
) -> Tuple[Dict[str, Any] | None, str | None]:
    if not adapter_path:
        return None, None
    adapter = Path(adapter_path).expanduser()
    if not adapter.exists():
        return None, None
    candidates = []
    if explicit_run_config:
        candidates.append(Path(explicit_run_config).expanduser().resolve())
    candidates.extend([adapter / "run_config.json", adapter.parent / "run_config.json"])
    for path in candidates:
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"{path} must contain a JSON object")
            return value, str(path.resolve())
    return None, None


def _same_local_path(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()


def _validate_reward_provenance(
    args: argparse.Namespace,
    run_config: Mapping[str, Any] | None,
    reference_provenance: Mapping[str, Any] | None,
    policy_training_provenance: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "training_run_config_found": run_config is not None,
        "training_beta_verified": None,
        "training_reference_verified": None,
        "training_reference_identity_source": None,
        "recorded_reference_path_matches": None,
    }
    if not args.reference_adapter_path or run_config is None:
        return result
    if "beta" in run_config:
        training_beta = float(run_config["beta"])
        if not math.isclose(training_beta, args.beta, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Reward beta mismatch: training run used {training_beta}, evaluator got {args.beta}"
            )
        result["training_beta_verified"] = True
    training_reference = str(run_config.get("sft_adapter", "")).strip()
    result["recorded_reference_path_matches"] = _same_local_path(
        training_reference, args.reference_adapter_path
    )
    expected_hash = (
        policy_training_provenance.get("sft_initialization_adapter_sha256")
        if isinstance(policy_training_provenance, Mapping)
        else None
    )
    supplied_hash = (
        reference_provenance.get("content_sha256")
        if isinstance(reference_provenance, Mapping)
        else None
    )
    if not expected_hash or not supplied_hash or supplied_hash != expected_hash:
        raise ValueError(
            "reference_adapter_path content is not the manifest-bound SFT "
            "initialization/reference used by preference training: "
            f"expected_sha256={expected_hash!r}, supplied_sha256={supplied_hash!r}"
        )
    result["training_reference_verified"] = True
    result["training_reference_identity_source"] = (
        "policy_manifest_sft_initialization_adapter_sha256"
    )
    return result


def _validate_policy_scoring_config(
    args: argparse.Namespace,
    artifact: Path,
    run_config: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    checks: Dict[str, Any] = {
        "training_run_config_found": run_config is not None,
        "token_budgets_verified": None,
        "artifact_path_verified": None,
        "model_identifier_verified": None,
    }
    if run_config is None:
        return checks
    for key in ("cutoff_len", "max_prompt_length", "max_response_length"):
        if key in run_config and int(run_config[key]) != int(getattr(args, key)):
            raise ValueError(
                f"Candidate scoring {key}={getattr(args, key)} differs from policy "
                f"training {key}={run_config[key]}"
            )
    checks["token_budgets_verified"] = all(
        key in run_config
        for key in ("cutoff_len", "max_prompt_length", "max_response_length")
    )
    trained_artifact = str(run_config.get("artifact_dir", "")).strip()
    if trained_artifact:
        checks["artifact_path_verified"] = (
            Path(trained_artifact).expanduser().resolve() == artifact
        )
    trained_model = str(run_config.get("model_name", "")).strip()
    if trained_model:
        local_comparison = (
            Path(trained_model).expanduser().exists()
            or Path(args.model_name).expanduser().exists()
            or trained_model.startswith(".")
            or args.model_name.startswith(".")
        )
        matches = (
            _same_local_path(trained_model, args.model_name)
            if local_comparison
            else trained_model == args.model_name
        )
        checks["model_identifier_verified"] = matches
    return checks


def _response_ids(tokenizer, title: str, max_response_length: int) -> Tuple[int, ...]:
    ids = list(tokenizer(str(title), add_special_tokens=False)["input_ids"])
    eos = tokenizer.eos_token_id
    if eos is not None and (not ids or ids[-1] != int(eos)):
        ids.append(int(eos))
    ids = ids[:max_response_length]
    if eos is not None and ids:
        ids[-1] = int(eos)
    return tuple(int(value) for value in ids)


def validate_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer,
    ks: Sequence[int],
    max_prompt_length: int,
    max_response_length: int,
    allow_response_truncation: bool,
    allow_token_collisions: bool = False,
) -> Dict[str, Any]:
    if tokenizer.eos_token_id is None:
        raise ValueError("Candidate ranking requires tokenizer.eos_token_id")
    ids = [str(row.get("id", "")).strip() for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Artifact IDs are empty or duplicated")
    unique_titles = sorted(
        {str(title) for row in rows for title in row.get("candidates", [])}
    )
    encoded_titles: Dict[str, Tuple[int, ...]] = {}
    truncated_titles = []
    for title in unique_titles:
        if not title or title != title.strip():
            raise ValueError(f"Candidate title is empty or not materialized/trimmed: {title!r}")
        raw_ids = list(tokenizer(title, add_special_tokens=False)["input_ids"])
        eos_extra = int(tokenizer.eos_token_id is not None and (
            not raw_ids or raw_ids[-1] != int(tokenizer.eos_token_id)
        ))
        if len(raw_ids) + eos_extra > max_response_length:
            truncated_titles.append(title)
        encoded_titles[title] = _response_ids(tokenizer, title, max_response_length)
        if not encoded_titles[title]:
            raise ValueError(f"Candidate title has no response tokens: {title!r}")
    if truncated_titles and not allow_response_truncation:
        raise ValueError(
            f"{len(truncated_titles)} candidate titles exceed max_response_length="
            f"{max_response_length}; first={truncated_titles[:3]}. Increase the budget, or "
            "pass --allow_response_truncation only to reproduce a known truncated training run."
        )

    prompt_truncated = 0
    candidate_sizes = []
    token_collision_examples = 0
    for row in rows:
        example_id = str(row["id"])
        prompt = str(row.get("prompt", ""))
        if not prompt:
            raise ValueError(f"{example_id}: prompt is empty")
        if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > max_prompt_length:
            prompt_truncated += 1
        candidates = [str(value) for value in row.get("candidates", [])]
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError(f"{example_id}: candidate slate is empty or duplicated")
        chosen = str(row.get("chosen", ""))
        if candidates.count(chosen) != 1:
            raise ValueError(f"{example_id}: chosen must occur exactly once in candidates")
        if len(candidates) < max(ks):
            raise ValueError(
                f"{example_id}: only {len(candidates)} candidates, but max K is {max(ks)}"
            )
        candidate_sizes.append(len(candidates))
        signatures = [encoded_titles[title] for title in candidates]
        if len(signatures) != len(set(signatures)):
            token_collision_examples += 1
            if not allow_token_collisions:
                collisions: Dict[Tuple[int, ...], List[str]] = {}
                for title, signature in zip(candidates, signatures):
                    collisions.setdefault(signature, []).append(title)
                examples = [titles for titles in collisions.values() if len(titles) > 1]
                raise ValueError(
                    f"{example_id}: distinct candidate strings share the same scored token "
                    f"sequence (often due to response truncation): {examples[:3]}. Increase "
                    "max_response_length; --allow_token_collisions is debugging only."
                )
    return {
        "encoded_titles": encoded_titles,
        "candidate_size_distribution": {
            str(size): candidate_sizes.count(size) for size in sorted(set(candidate_sizes))
        },
        "n_unique_candidate_titles": len(unique_titles),
        "n_response_titles_truncated": len(truncated_titles),
        "n_prompt_examples_left_truncated": prompt_truncated,
        "n_examples_with_candidate_token_collision": token_collision_examples,
    }


def validate_frozen_ranking_rows(
    rows: Sequence[Mapping[str, Any]],
    catalog: set[str],
    ks: Sequence[int],
) -> None:
    """Cheap whole-split semantic checks, performed before smoke-test slicing."""

    ids = [str(row.get("id", "")).strip() for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Frozen ranking split IDs are empty or duplicated")
    required_size = max(ks)
    for row in rows:
        example_id = str(row["id"])
        if not str(row.get("prompt", "")):
            raise ValueError(f"{example_id}: prompt is empty")
        candidates = [str(value) for value in row.get("candidates", [])]
        if not candidates or len(candidates) != len(set(candidates)):
            raise ValueError(f"{example_id}: candidate slate is empty or duplicated")
        if len(candidates) < required_size:
            raise ValueError(
                f"{example_id}: only {len(candidates)} candidates, but max K is "
                f"{required_size}"
            )
        if any(not title or title != title.strip() for title in candidates):
            raise ValueError(
                f"{example_id}: candidate titles must be non-empty materialized strings"
            )
        chosen = str(row.get("chosen", ""))
        if not chosen or candidates.count(chosen) != 1:
            raise ValueError(
                f"{example_id}: chosen must occur exactly once in candidates"
            )
        if chosen not in catalog:
            raise ValueError(f"{example_id}: chosen is absent from the frozen catalog")
        missing = [title for title in candidates if title not in catalog]
        if missing:
            raise ValueError(
                f"{example_id}: candidate titles are absent from the frozen catalog; "
                f"first={missing[:3]}"
            )


def score_all_candidates(
    model,
    rows: Sequence[Mapping[str, Any]],
    collator: CompletionOnlyCollator,
    batch_size: int,
    label: str,
    score_batching: str = "flat",
) -> Tuple[List[List[float]], List[List[int]]]:
    scores: List[List[float | None]] = [
        [None] * len(row["candidates"]) for row in rows
    ]
    counts: List[List[int | None]] = [
        [None] * len(row["candidates"]) for row in rows
    ]
    features: List[Dict[str, Any]] = []
    locations: List[Tuple[int, int]] = []
    completed = 0
    total = sum(len(row["candidates"]) for row in rows)

    if score_batching == "prompt_slate":
        for row_index, row in enumerate(rows):
            candidates = list(row["candidates"])
            if len(candidates) > batch_size:
                raise ValueError(
                    "prompt_slate scoring requires score_batch_size to hold the "
                    "entire real slate in one forward call; "
                    f"{row.get('id')} has {len(candidates)}, capacity={batch_size}"
                )
            chosen = str(row.get("chosen", ""))
            if candidates.count(chosen) != 1:
                raise ValueError(
                    f"{row.get('id')}: prompt_slate padding requires exactly one chosen"
                )
            actual_size = len(candidates)
            prompt_features = [
                {
                    "id": f"{row['id']}::{candidate_index}",
                    "prompt": row["prompt"],
                    "chosen": candidate,
                }
                for candidate_index, candidate in enumerate(candidates)
            ]
            # Match the v2 training forward shape exactly.  The padded chosen
            # copies are discarded immediately, so they cannot enter ranking or
            # mass metrics; they only make every prompt-slate forward use the
            # declared fixed capacity (important for auditable 4-bit scoring).
            prompt_features.extend(
                {
                    "id": f"{row['id']}::masked-padding-{padding_index}",
                    "prompt": row["prompt"],
                    "chosen": chosen,
                }
                for padding_index in range(batch_size - actual_size)
            )
            batch = collator(prompt_features)
            values, token_counts = sequence_logps_from_batch(model, batch)
            scores[row_index] = [
                float(value) for value in values[:actual_size].tolist()
            ]
            counts[row_index] = [
                int(value) for value in token_counts[:actual_size].tolist()
            ]
            completed += actual_size
            if completed % 1000 < actual_size or completed == total:
                print(
                    f"{label}: scored {completed}/{total} prompt-candidate sequences",
                    flush=True,
                )
        return (
            [[float(value) for value in row] for row in scores],
            [[int(value) for value in row] for row in counts],
        )
    if score_batching != "flat":
        raise ValueError(f"Unknown score_batching: {score_batching}")

    def flush() -> None:
        nonlocal completed
        if not features:
            return
        batch = collator(features)
        values, token_counts = sequence_logps_from_batch(model, batch)
        for location, value, count in zip(
            locations, values.tolist(), token_counts.tolist()
        ):
            row_index, candidate_index = location
            scores[row_index][candidate_index] = float(value)
            counts[row_index][candidate_index] = int(count)
        completed += len(features)
        if completed % 1000 < len(features) or completed == total:
            print(f"{label}: scored {completed}/{total} prompt-candidate sequences", flush=True)
        features.clear()
        locations.clear()

    for row_index, row in enumerate(rows):
        for candidate_index, candidate in enumerate(row["candidates"]):
            features.append(
                {
                    "id": f"{row['id']}::{candidate_index}",
                    "prompt": row["prompt"],
                    "chosen": candidate,
                }
            )
            locations.append((row_index, candidate_index))
            if len(features) == batch_size:
                flush()
    flush()
    if any(value is None for row in scores for value in row):
        raise AssertionError("Internal error: a candidate was not scored")
    return (
        [[float(value) for value in row] for row in scores],
        [[int(value) for value in row] for row in counts],
    )


def load_score_release(
    args: argparse.Namespace,
    tokenizer,
    rows: Sequence[Mapping[str, Any]],
    collator: CompletionOnlyCollator,
    adapter_path: str,
    label: str,
) -> Tuple[List[List[float]], List[List[int]]]:
    model = load_inference_model(args.model_name, adapter_path, args.load_in_4bit)
    scores, counts = score_all_candidates(
        model,
        rows,
        collator,
        args.score_batch_size,
        label,
        args.score_batching,
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scores, counts


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("No rows to write")
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _metric_names(ks: Sequence[int], prefix: str = "") -> List[str]:
    names = [f"{prefix}overall_accuracy", f"{prefix}mrr"]
    for k in ks:
        names.extend([f"{prefix}hr_at_{k}", f"{prefix}ndcg_at_{k}"])
    return names


def _reward_margin_metrics(
    chosen_reward: float,
    rejected_rewards: Sequence[float],
    prefix: str,
) -> Dict[str, float]:
    if not rejected_rewards:
        raise ValueError("Reward diagnostics require at least one rejected item")
    margins = [chosen_reward - value for value in rejected_rewards]
    return {
        f"{prefix}pairwise_accuracy": (
            sum(value > 0 for value in margins) / len(margins)
        ),
        f"{prefix}all_accuracy": float(all(value > 0 for value in margins)),
        f"{prefix}min_margin": min(margins),
        f"{prefix}rejected_mean_implicit_reward": (
            sum(rejected_rewards) / len(rejected_rewards)
        ),
    }


def main() -> None:
    args = parse_args()
    if not str(args.output_dir).strip():
        raise ValueError("output_dir expanded to an empty string")
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    ranking_config_path = output / "ranking_config.json"
    ranking_config_path.write_text(
        json.dumps(
            {
                "metric_schema_version": 3,
                "result_family": "candidate_ranking",
                "protocol": "candidate_ranking",
                "completed": False,
                "status": "ranking_validation_in_progress",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    ks = sorted(set(args.ks))
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("ks must contain positive integers")
    if args.beta <= 0 or args.score_batch_size <= 0:
        raise ValueError("beta and score_batch_size must be positive")
    if args.bootstrap_samples <= 0 or args.bootstrap_batch_size <= 0:
        raise ValueError("bootstrap_samples and bootstrap_batch_size must be positive")
    if args.max_samples < 0:
        raise ValueError("max_samples must be non-negative; 0 means all")
    if args.max_samples > 0 and not args.allow_smoke_subset:
        raise ValueError(
            "max_samples>0 is smoke-only; pass --allow_smoke_subset explicitly. "
            "Such output is rejected by the paper builder."
        )
    if args.max_prompt_length <= 0 or args.max_response_length <= 0:
        raise ValueError("token budgets must be positive")
    if args.max_prompt_length + args.max_response_length > args.cutoff_len:
        raise ValueError("max_prompt_length + max_response_length exceeds cutoff_len")
    _validate_local_path("adapter_path", args.adapter_path)
    _validate_local_path("reference_adapter_path", args.reference_adapter_path)

    artifact = Path(args.artifact_dir).expanduser().resolve()
    for name in (f"{args.split}.jsonl", "catalog.json", "manifest.json"):
        if not (artifact / name).is_file():
            raise FileNotFoundError(artifact / name)
    all_rows = read_records(artifact / f"{args.split}.jsonl")
    manifest, artifact_hashes = validate_artifact_manifest(
        artifact, args.split, full_split_count=len(all_rows)
    )
    catalog = set(load_catalog(artifact / "catalog.json"))
    recorded_catalog_size = manifest.get("catalog_size")
    if recorded_catalog_size is None or int(recorded_catalog_size) != len(catalog):
        raise ValueError(
            "Frozen artifact catalog_size mismatch: "
            f"manifest={recorded_catalog_size}, actual={len(catalog)}"
        )
    validate_frozen_ranking_rows(all_rows, catalog, ks)
    rows = all_rows
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    if not rows:
        raise ValueError("No ranking examples")
    evaluated_ids = [str(row["id"]) for row in rows]
    evaluated_ids_sha256 = sha256_json(evaluated_ids)
    formal_evaluation_eligible = (
        args.max_samples == 0
        and not args.allow_response_truncation
        and not args.allow_token_collisions
    )

    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model_name)
    if tokenizer.eos_token_id is None:
        raise ValueError(
            "Candidate policy ranking is defined to include EOS, but this tokenizer "
            "does not provide eos_token_id"
        )
    tokenizer.padding_side = "right"
    validation = validate_rows(
        rows,
        tokenizer,
        ks,
        args.max_prompt_length,
        args.max_response_length,
        args.allow_response_truncation,
        args.allow_token_collisions,
    )
    encoded_titles = validation.pop("encoded_titles")
    collator = CompletionOnlyCollator(
        tokenizer,
        max_length=args.cutoff_len,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
    )
    policy_provenance = _adapter_provenance(
        args.adapter_path, "evaluated_policy_adapter"
    )
    policy_training_provenance = adapter_run_config_provenance(
        args.adapter_path,
        "evaluated_policy_training_run",
        args.policy_run_config,
    )
    if args.adapter_path and (
        policy_training_provenance.get("found") is not True
        or policy_training_provenance.get("training_seed") is None
        or policy_training_provenance.get("checkpoint_binding_verified") is not True
        or not policy_training_provenance.get(
            "experimental_training_signature_sha256"
        )
        or policy_training_provenance.get(
            "missing_required_training_config_fields"
        ) not in ([], ())
        or policy_training_provenance.get("binding_strength") not in {
            "training_time_atomic",
            "posthoc_existing_run_config",
            "user_attested_posthoc",
        }
    ):
        raise ValueError(
            "Schema-v3 evaluation requires a policy_manifest.json that binds the "
            "adapter hash to its run_config and true training seed. Run "
            "scripts.bind_policy_manifest once for an existing checkpoint."
        )
    training_seed = policy_training_provenance.get("training_seed")
    training_neg_num = policy_training_provenance.get("training_config", {}).get(
        "neg_num", "not_applicable"
    )
    policy_adapter_sha256 = (
        policy_provenance.get("content_sha256")
        if isinstance(policy_provenance, dict)
        else None
    )
    evaluated_base_model_provenance = base_model_provenance(args.model_name)
    if args.adapter_path and not evaluated_base_model_provenance.get("identity_sha256"):
        raise ValueError(
            "Formal schema-v3 evaluation requires a locally hashed base-model identity"
        )
    if args.adapter_path and evaluated_base_model_provenance.get(
        "weight_content_hashed"
    ) is not True:
        raise ValueError(
            "Formal schema-v3 evaluation requires SHA-256 hashes of base-model weights"
        )
    reference_provenance = _adapter_provenance(
        args.reference_adapter_path, "frozen_sft_reference_for_diagnostics"
    )
    policy_run_config, policy_run_config_path = _load_policy_run_config(
        args.adapter_path,
        str(policy_training_provenance.get("path") or args.policy_run_config),
    )
    policy_run_config_sha256 = (
        sha256_file(policy_run_config_path) if policy_run_config_path else None
    )
    if policy_run_config_path and (
        policy_training_provenance.get("path") != policy_run_config_path
        or policy_training_provenance.get("sha256") != policy_run_config_sha256
    ):
        raise RuntimeError("Conflicting policy run_config provenance")
    policy_scoring_provenance = _validate_policy_scoring_config(
        args, artifact, policy_run_config
    )
    if args.adapter_path and not all(
        policy_scoring_provenance.get(key) is True
        for key in (
            "training_run_config_found",
            "token_budgets_verified",
        )
    ):
        raise ValueError(
            "Policy run_config does not fully verify model/artifact/token scoring provenance"
        )
    if args.adapter_path and policy_training_provenance.get(
        "artifact_manifest_sha256"
    ) != artifact_hashes["manifest"]:
        raise ValueError("Ranking artifact differs from the manifest-bound training artifact")
    bound_artifact_hashes = policy_training_provenance.get("artifact_content_sha256")
    _, initial_training_artifact_hashes = validate_training_artifact_manifest(
        artifact
    )
    if args.adapter_path and (
        not isinstance(bound_artifact_hashes, dict)
        or bound_artifact_hashes != initial_training_artifact_hashes
        or bound_artifact_hashes.get(args.split) != artifact_hashes["split"]
        or bound_artifact_hashes.get("catalog") != artifact_hashes["catalog"]
    ):
        raise ValueError(
            "Ranking split/catalog content differs from the training-time binding"
        )
    trained_base_model_provenance = policy_training_provenance.get(
        "base_model_provenance"
    )
    if args.adapter_path and (
        not isinstance(trained_base_model_provenance, dict)
        or trained_base_model_provenance.get("identity_sha256")
        != evaluated_base_model_provenance.get("identity_sha256")
    ):
        raise ValueError(
            "Ranking base model differs from the manifest-bound training base model"
        )
    adapter_base = str(
        (policy_provenance or {}).get("base_model_name_or_path") or ""
    ).strip()
    if args.adapter_path and not adapter_base:
        raise ValueError("adapter_config.json is missing base_model_name_or_path")
    declared_path = Path(adapter_base).expanduser() if adapter_base else None
    declaration_resolvable = bool(
        declared_path is not None
        and declared_path.exists()
    )
    declaration_matches = bool(
        declaration_resolvable
        and base_model_provenance(adapter_base).get("identity_sha256")
        == evaluated_base_model_provenance.get("identity_sha256")
    )
    if args.adapter_path and declaration_resolvable and not declaration_matches:
        raise ValueError(
            "adapter_config base_model_name_or_path resolves to different base weights"
        )
    policy_training_compatibility = {
        **policy_scoring_provenance,
        "artifact_manifest_hash_verified": bool(args.adapter_path),
        "artifact_content_identity_verified": bool(args.adapter_path),
        "artifact_content_hashes_verified": bool(args.adapter_path),
        "all_training_artifact_content_hashes_verified": bool(args.adapter_path),
        "base_model_identity_verified": bool(args.adapter_path),
        "base_model_weight_content_verified": bool(args.adapter_path),
        "adapter_base_model_binding_verified": bool(args.adapter_path),
        "adapter_declared_base_model_verified": declaration_matches,
        "adapter_base_model_declaration_status": (
            "directly_verified"
            if declaration_matches
            else "legacy_unresolvable_declaration_manifest_content_binding_used"
        ),
    }
    reward_provenance = _validate_reward_provenance(
        args,
        policy_run_config,
        reference_provenance,
        policy_training_provenance,
    )
    ranking_config_path.write_text(
        json.dumps(
            {
                **vars(args),
                "metric_schema_version": 3,
                "result_family": "candidate_ranking",
                "protocol": "candidate_ranking",
                "artifact_dir_resolved": str(artifact),
                "model_name_resolved_or_identifier": _resolved_local_or_identifier(
                    args.model_name
                ),
                "adapter_path_resolved_or_identifier": _resolved_local_or_identifier(
                    args.adapter_path
                ),
                "reference_adapter_path_resolved_or_identifier": (
                    _resolved_local_or_identifier(args.reference_adapter_path)
                ),
                "policy_adapter_provenance": policy_provenance,
                "policy_training_run_provenance": policy_training_provenance,
                "policy_training_compatibility": policy_training_compatibility,
                "base_model_provenance": evaluated_base_model_provenance,
                "training_seed": training_seed,
                "experimental_training_signature_sha256": policy_training_provenance.get(
                    "experimental_training_signature_sha256"
                ),
                "binding_strength": policy_training_provenance.get("binding_strength"),
                "training_family": policy_training_provenance.get("training_family"),
                "training_neg_num": training_neg_num,
                "sft_initialization_adapter_sha256": policy_training_provenance.get(
                    "sft_initialization_adapter_sha256"
                ),
                "sft_initialization_training_seed": policy_training_provenance.get(
                    "sft_initialization_training_seed"
                ),
                "training_artifact_content_sha256": policy_training_provenance.get(
                    "training_artifact_content_sha256"
                ),
                "training_control_signature_sha256": policy_training_provenance.get(
                    "training_control_signature_sha256"
                ),
                "evaluated_ids_sha256": evaluated_ids_sha256,
                "n_full_split_examples": len(all_rows),
                "n_evaluated_examples": len(rows),
                "formal_evaluation_eligible": formal_evaluation_eligible,
                "policy_adapter_sha256": policy_adapter_sha256,
                "reference_adapter_provenance": reference_provenance,
                "catalog_sha256": artifact_hashes["catalog"],
                "split_sha256": artifact_hashes["split"],
                "manifest_sha256": artifact_hashes["manifest"],
                "completed": False,
                "status": "candidate_scoring_in_progress",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    policy_scores, token_counts = load_score_release(
        args, tokenizer, rows, collator, args.adapter_path, "policy"
    )
    reference_scores: List[List[float]] | None = None
    if args.reference_adapter_path:
        reference_scores, reference_counts = load_score_release(
            args,
            tokenizer,
            rows,
            collator,
            args.reference_adapter_path,
            "reference",
        )
        if reference_counts != token_counts:
            raise AssertionError("Policy/reference token counts differ")

    training_k: int | None = None
    training_k_status = "not_requested_without_reference"
    if reference_scores is not None:
        raw_training_k = (
            policy_run_config.get("neg_num") if policy_run_config is not None else None
        )
        if raw_training_k is None:
            training_k_status = "omitted_no_preference_training_neg_num_in_run_config"
        elif args.split != "validation":
            training_k_status = "omitted_test_split_has_no_frozen_negative_pool"
        else:
            training_k = int(raw_training_k)
            if training_k <= 0:
                raise ValueError(f"Invalid neg_num in policy run_config: {training_k}")
            for row in rows:
                pool = [str(value) for value in row.get("negative_pool", [])]
                candidates = [str(value) for value in row.get("candidates", [])]
                chosen = str(row.get("chosen", ""))
                if len(pool) < training_k:
                    raise ValueError(
                        f"{row.get('id')}: negative_pool has {len(pool)} items but "
                        f"training run used K={training_k}"
                    )
                selected = pool[:training_k]
                if len(selected) != len(set(selected)) or any(
                    value == chosen or value not in candidates for value in selected
                ):
                    raise ValueError(
                        f"{row.get('id')}: frozen negative_pool[:{training_k}] is invalid"
                    )
            training_k_status = "computed_from_frozen_validation_negative_pool"

    per_example: List[Dict[str, Any]] = []
    score_records: List[Dict[str, Any]] = []
    ranking_catalog_scope = catalog_scope_from_manifest(manifest)
    resolved_model_identifier = _resolved_local_or_identifier(args.model_name)
    scoring_parameters = {
        "score": "response_total_logp_including_eos_without_length_normalization",
        "cutoff_len": args.cutoff_len,
        "max_prompt_length": args.max_prompt_length,
        "max_response_length": args.max_response_length,
        "load_in_4bit": args.load_in_4bit,
        "score_batch_size": args.score_batch_size,
        "score_batching": args.score_batching,
        "score_batch_size_semantics": (
            "maximum_prompt_slate_width"
            if args.score_batching == "prompt_slate"
            else "flat_sequence_batch_size"
        ),
        "prompt_slate_padding": (
            "chosen_copy_to_fixed_capacity_discarded_after_forward"
            if args.score_batching == "prompt_slate"
            else "not_applicable"
        ),
        "library_versions": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
        },
    }
    ranking_scoring_signature = json.dumps(
        scoring_parameters,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    for row_index, row in enumerate(rows):
        candidates = [str(value) for value in row["candidates"]]
        chosen = str(row["chosen"])
        chosen_index = candidates.index(chosen)
        scores = policy_scores[row_index]
        counts = token_counts[row_index]
        rank, order, tie_size = stable_rank(scores, chosen_index)
        normalized_scores = [score / count for score, count in zip(scores, counts)]
        normalized_rank, normalized_order, _ = stable_rank(normalized_scores, chosen_index)
        metrics = ranking_metrics_from_rank(rank, ks)
        sensitivity = ranking_metrics_from_rank(normalized_rank, ks)
        record: Dict[str, Any] = {
            "id": str(row["id"]),
            "user_id": str(row.get("user_id", "")).strip() or str(row["id"]),
            "result_family": "candidate_ranking",
            "protocol": "candidate_ranking",
            "dataset": str(manifest.get("dataset", "")),
            "split": args.split,
            "catalog_scope": ranking_catalog_scope,
            "catalog_sha256": artifact_hashes["catalog"],
            "generation_catalog_sha256": artifact_hashes["catalog"],
            "split_sha256": artifact_hashes["split"],
            "evaluation_seed": args.seed,
            "generation_seed": "not_applicable",
            "training_seed": training_seed,
            "experimental_training_signature_sha256": policy_training_provenance.get(
                "experimental_training_signature_sha256"
            ),
            "binding_strength": policy_training_provenance.get("binding_strength"),
            "training_family": policy_training_provenance.get("training_family"),
            "training_neg_num": training_neg_num,
            "sft_initialization_adapter_sha256": policy_training_provenance.get(
                "sft_initialization_adapter_sha256"
            ),
            "sft_initialization_training_seed": policy_training_provenance.get(
                "sft_initialization_training_seed"
            ),
            "training_artifact_content_sha256": policy_training_provenance.get(
                "training_artifact_content_sha256"
            ),
            "training_control_signature_sha256": policy_training_provenance.get(
                "training_control_signature_sha256"
            ),
            "evaluated_ids_sha256": evaluated_ids_sha256,
            "n_full_split_examples": len(all_rows),
            "n_evaluated_examples": len(rows),
            "formal_evaluation_eligible": formal_evaluation_eligible,
            "policy_adapter_sha256": policy_adapter_sha256,
            "policy_training_run_sha256": policy_training_provenance.get("sha256"),
            "policy_manifest_sha256": policy_training_provenance.get(
                "policy_manifest_sha256"
            ),
            "base_model_identity_sha256": evaluated_base_model_provenance.get(
                "identity_sha256"
            ),
            "model_name": resolved_model_identifier,
            "decoding_signature": ranking_scoring_signature,
            "candidate_count": len(candidates),
            "ground_truth": chosen,
            "ground_truth_index": chosen_index,
            "ground_truth_rank": rank,
            "predicted_title": candidates[order[0]],
            "predicted_index": order[0],
            "ground_truth_policy_logp": scores[chosen_index],
            "predicted_policy_logp": scores[order[0]],
            "ground_truth_response_token_count_including_eos": counts[chosen_index],
            "chosen_score_tie_size": tie_size,
            "chosen_score_tied": float(tie_size > 1),
            "candidate_token_collision": float(
                len({encoded_titles[title] for title in candidates}) < len(candidates)
            ),
            **metrics,
        }
        record.update(
            {f"mean_logp_{key}": value for key, value in sensitivity.items()}
        )
        candidate_details = []
        rewards = None
        if reference_scores is not None:
            refs = reference_scores[row_index]
            rewards = [args.beta * (policy - reference) for policy, reference in zip(scores, refs)]
            full_slate_rejected_rewards = [
                value for index, value in enumerate(rewards) if index != chosen_index
            ]
            record.update(
                {
                    "chosen_implicit_reward": rewards[chosen_index],
                    "chosen_log_ratio": scores[chosen_index] - refs[chosen_index],
                    "reward_full_slate_negative_count": len(
                        full_slate_rejected_rewards
                    ),
                }
            )
            record.update(
                _reward_margin_metrics(
                    rewards[chosen_index],
                    full_slate_rejected_rewards,
                    "reward_full_slate_",
                )
            )
            if training_k is not None:
                selected_indices = [
                    candidates.index(value)
                    for value in [
                        str(raw) for raw in list(row["negative_pool"])[:training_k]
                    ]
                ]
                record["reward_training_k_negative_count"] = training_k
                record.update(
                    _reward_margin_metrics(
                        rewards[chosen_index],
                        [rewards[index] for index in selected_indices],
                        "reward_training_k_",
                    )
                )
        for candidate_index, title in enumerate(candidates):
            detail = {
                "index": candidate_index,
                "title": title,
                "policy_logp_sum_including_eos": scores[candidate_index],
                "response_token_count_including_eos": counts[candidate_index],
                "policy_logp_mean_sensitivity_only": normalized_scores[candidate_index],
                "policy_rank": order.index(candidate_index) + 1,
                "mean_logp_rank_sensitivity_only": normalized_order.index(candidate_index) + 1,
                "is_ground_truth": candidate_index == chosen_index,
            }
            if reference_scores is not None and rewards is not None:
                detail["reference_logp_sum_including_eos"] = reference_scores[row_index][candidate_index]
                detail["implicit_reward_beta_log_ratio"] = rewards[candidate_index]
            candidate_details.append(detail)
        per_example.append(record)
        score_records.append(
            {
                "id": str(row["id"]),
                "user_id": str(row.get("user_id", "")).strip() or str(row["id"]),
                "ground_truth": chosen,
                "ground_truth_rank": rank,
                "candidate_scores": candidate_details,
            }
        )

    primary_names = _metric_names(ks)
    sensitivity_names = _metric_names(ks, "mean_logp_")
    reward_names = (
        [
            "reward_full_slate_pairwise_accuracy",
            "reward_full_slate_all_accuracy",
            "reward_full_slate_min_margin",
            "reward_full_slate_rejected_mean_implicit_reward",
            "chosen_implicit_reward",
            "chosen_log_ratio",
        ]
        if reference_scores is not None
        else []
    )
    if training_k is not None:
        reward_names.extend(
            [
                "reward_training_k_pairwise_accuracy",
                "reward_training_k_all_accuracy",
                "reward_training_k_min_margin",
                "reward_training_k_rejected_mean_implicit_reward",
            ]
        )
    combined_summary, bootstrap = summarize_metrics(
        per_example,
        primary_names + sensitivity_names + reward_names,
        cluster_key="user_id",
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        bootstrap_batch_size=args.bootstrap_batch_size,
    )
    primary = {name: combined_summary[name] for name in primary_names}
    sensitivity_metrics = {
        name: combined_summary[name] for name in sensitivity_names
    }
    reward_metrics = (
        {name: combined_summary[name] for name in reward_names}
        if reward_names
        else None
    )

    _, final_artifact_hashes = validate_artifact_manifest(
        artifact, args.split, full_split_count=len(all_rows)
    )
    if final_artifact_hashes != artifact_hashes:
        raise RuntimeError(
            "Frozen artifact files changed during candidate scoring; results are invalid"
        )
    _, final_training_artifact_hashes = validate_training_artifact_manifest(artifact)
    if final_training_artifact_hashes != initial_training_artifact_hashes:
        raise RuntimeError(
            "Frozen train/validation/test/catalog files changed during candidate "
            "scoring; results are invalid"
        )
    if _adapter_provenance(args.adapter_path, "evaluated_policy_adapter") != policy_provenance:
        raise RuntimeError(
            "Policy adapter changed during candidate scoring; results are invalid"
        )
    if adapter_run_config_provenance(
        args.adapter_path,
        "evaluated_policy_training_run",
        args.policy_run_config,
    ) != policy_training_provenance:
        raise RuntimeError(
            "Policy training run_config changed during candidate scoring; results are invalid"
        )
    if base_model_provenance(args.model_name) != evaluated_base_model_provenance:
        raise RuntimeError("Base-model identity files changed during candidate scoring")
    if (
        _adapter_provenance(
            args.reference_adapter_path,
            "frozen_sft_reference_for_diagnostics",
        )
        != reference_provenance
    ):
        raise RuntimeError(
            "Reference adapter changed during candidate scoring; results are invalid"
        )
    if (
        policy_run_config_path
        and sha256_file(policy_run_config_path) != policy_run_config_sha256
    ):
        raise RuntimeError(
            "Policy training run_config changed during candidate scoring; results are invalid"
        )

    per_example_path = output / "per_example.csv"
    candidate_scores_path = output / "candidate_scores.jsonl"
    _write_csv(per_example_path, per_example)
    with candidate_scores_path.open("w", encoding="utf-8") as handle:
        for record in score_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    output_hashes = {
        "per_example_csv_sha256": sha256_file(per_example_path),
        "candidate_scores_jsonl_sha256": sha256_file(candidate_scores_path),
    }

    summary = {
        "metric_schema_version": 3,
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "seed": args.seed,
        "evaluation_seed": args.seed,
        "generation_seed": "not_applicable",
        "training_seed": training_seed,
        "experimental_training_signature_sha256": policy_training_provenance.get(
            "experimental_training_signature_sha256"
        ),
        "binding_strength": policy_training_provenance.get("binding_strength"),
        "training_family": policy_training_provenance.get("training_family"),
        "training_neg_num": training_neg_num,
        "sft_initialization_adapter_sha256": policy_training_provenance.get(
            "sft_initialization_adapter_sha256"
        ),
        "sft_initialization_training_seed": policy_training_provenance.get(
            "sft_initialization_training_seed"
        ),
        "training_artifact_content_sha256": policy_training_provenance.get(
            "training_artifact_content_sha256"
        ),
        "training_control_signature_sha256": policy_training_provenance.get(
            "training_control_signature_sha256"
        ),
        "policy_adapter_sha256": policy_adapter_sha256,
        "score_definition": (
            "response-only policy sequence total log-probability; EOS included; "
            "prompt and padding masked; no length normalization"
        ),
        "scoring_parameters": scoring_parameters,
        "n_examples": len(rows),
        "n_full_split_examples": len(all_rows),
        "n_evaluated_examples": len(rows),
        "evaluated_ids_sha256": evaluated_ids_sha256,
        "formal_evaluation_eligible": formal_evaluation_eligible,
        "candidate_size_distribution": validation["candidate_size_distribution"],
        "ks": ks,
        "metrics": primary,
        "bootstrap": bootstrap,
        "length_normalized_sensitivity_not_primary": sensitivity_metrics,
        "reward_diagnostics_not_primary": reward_metrics,
        "reward_diagnostic_protocol": {
            "definition": "beta * (policy sequence logp - frozen SFT reference sequence logp)",
            "beta": args.beta if reference_scores is not None else None,
            "reference_role": (
                (
                    "verified frozen SFT initialization/reference used by preference "
                    "training; mechanism diagnostic only"
                    if reward_provenance.get("training_reference_verified") is True
                    else "user-supplied comparison reference; identity as the preference-"
                    "training reference is unverified; diagnostic only"
                )
                if reference_scores is not None
                else None
            ),
            "full_slate_negative_count_by_candidate_size": {
                str(size): size - 1
                for size in sorted(
                    {len(row["candidates"]) for row in rows}
                )
            }
            if reference_scores is not None
            else None,
            "training_k": training_k,
            "training_k_status": training_k_status,
            "provenance_checks": reward_provenance,
        },
        "validation": validation,
        "tie_break": "descending score, then original slate index",
        "n_examples_with_chosen_score_tie": sum(
            int(row["chosen_score_tied"]) for row in per_example
        ),
        "model_name": args.model_name,
        "model_name_resolved_or_identifier": _resolved_local_or_identifier(
            args.model_name
        ),
        "adapter_path": args.adapter_path,
        "reference_adapter_path": args.reference_adapter_path or None,
        "policy_adapter_provenance": policy_provenance,
        "policy_training_run_provenance": policy_training_provenance,
        "policy_training_compatibility": policy_training_compatibility,
        "base_model_provenance": evaluated_base_model_provenance,
        "reference_adapter_provenance": reference_provenance,
        "policy_run_config_path": policy_run_config_path,
        "policy_run_config_sha256": (
            policy_run_config_sha256
        ),
        "policy_scoring_provenance_checks": policy_scoring_provenance,
        "artifact_dir": str(artifact),
        "dataset": manifest.get("dataset"),
        "split": args.split,
        "split_sha256": artifact_hashes["split"],
        "catalog_sha256": artifact_hashes["catalog"],
        "generation_catalog_sha256": artifact_hashes["catalog"],
        "manifest_sha256": artifact_hashes["manifest"],
        "catalog_scope": ranking_catalog_scope,
        "catalog_definition": manifest.get("catalog_definition"),
        "input_integrity": {
            "artifact_stable_during_scoring": True,
            "all_training_artifact_content_hashes_stable": True,
            "policy_adapter_stable_during_scoring": True,
            "reference_adapter_stable_during_scoring": True,
        },
        "output_integrity": output_hashes,
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = {
        **vars(args),
        "ks": ks,
        "artifact_dir_resolved": str(artifact),
        "model_name_resolved_or_identifier": _resolved_local_or_identifier(args.model_name),
        "adapter_path_resolved_or_identifier": _resolved_local_or_identifier(
            args.adapter_path
        ),
        "reference_adapter_path_resolved_or_identifier": (
            _resolved_local_or_identifier(args.reference_adapter_path)
        ),
        "metric_schema_version": 3,
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "policy_adapter_provenance": policy_provenance,
        "policy_training_run_provenance": policy_training_provenance,
        "policy_training_compatibility": policy_training_compatibility,
        "base_model_provenance": evaluated_base_model_provenance,
        "training_seed": training_seed,
        "experimental_training_signature_sha256": policy_training_provenance.get(
            "experimental_training_signature_sha256"
        ),
        "binding_strength": policy_training_provenance.get("binding_strength"),
        "training_family": policy_training_provenance.get("training_family"),
        "training_neg_num": training_neg_num,
        "sft_initialization_adapter_sha256": policy_training_provenance.get(
            "sft_initialization_adapter_sha256"
        ),
        "sft_initialization_training_seed": policy_training_provenance.get(
            "sft_initialization_training_seed"
        ),
        "training_artifact_content_sha256": policy_training_provenance.get(
            "training_artifact_content_sha256"
        ),
        "training_control_signature_sha256": policy_training_provenance.get(
            "training_control_signature_sha256"
        ),
        "policy_adapter_sha256": policy_adapter_sha256,
        "reference_adapter_provenance": reference_provenance,
        "catalog_sha256": artifact_hashes["catalog"],
        "split_sha256": artifact_hashes["split"],
        "manifest_sha256": artifact_hashes["manifest"],
        **output_hashes,
        "metrics_json_sha256": sha256_file(metrics_path),
        "n_examples": len(rows),
        "n_full_split_examples": len(all_rows),
        "n_evaluated_examples": len(rows),
        "evaluated_ids_sha256": evaluated_ids_sha256,
        "formal_evaluation_eligible": formal_evaluation_eligible,
        "completed": True,
        "status": "completed",
    }
    ranking_config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
