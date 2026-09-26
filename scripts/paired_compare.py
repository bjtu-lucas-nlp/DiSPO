#!/usr/bin/env python3
"""Paired crossed bootstrap across training seeds and matched user clusters."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


RANKING_DEFAULTS = ["overall_accuracy", "ndcg_at_10", "mrr"]
GENERATION_DEFAULTS = [
    "strict_catalog_violation_top1",
    "canonical_catalog_violation_top1",
    "trajectory_support_loss_top1",
]

PROVENANCE_FIELDS = [
    "result_family",
    "protocol",
    "dataset",
    "split",
    "catalog_scope",
    "catalog_sha256",
    "generation_catalog_sha256",
    "split_sha256",
    "evaluation_seed",
    "generation_seed",
    "training_seed",
    "experimental_training_signature_sha256",
    "binding_strength",
    "training_family",
    "training_neg_num",
    "sft_initialization_adapter_sha256",
    "sft_initialization_training_seed",
    "training_artifact_content_sha256",
    "training_control_signature_sha256",
    "policy_adapter_sha256",
    "policy_training_run_sha256",
    "policy_manifest_sha256",
    "base_model_identity_sha256",
    "model_name",
    "decoding_signature",
    "evaluated_ids_sha256",
    "n_full_split_examples",
    "n_evaluated_examples",
    "formal_evaluation_eligible",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_seed_path(value: str) -> Tuple[int, Path]:
    try:
        raw_seed, raw_path = value.split("=", 1)
        return int(raw_seed), Path(raw_path).expanduser().resolve()
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("Expected SEED=/path/to/per_example.csv") from error


def read_csv(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows) or not indexed:
        raise ValueError(f"{path}: IDs are duplicated or data is empty")
    return indexed


def file_provenance(
    rows: Mapping[str, Mapping[str, str]],
    path: Path,
) -> Dict[str, str]:
    metadata: Dict[str, str] = {}
    for field in PROVENANCE_FIELDS:
        values = {str(row.get(field, "")).strip() for row in rows.values()}
        if "" in values or len(values) != 1:
            raise ValueError(
                f"{path}: provenance field {field!r} is missing or not constant"
            )
        metadata[field] = next(iter(values))
    return metadata


def verify_per_example_file(path: Path) -> Dict[str, object]:
    metrics_path = path.parent / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Missing sibling metrics.json for paired input: {path}"
        )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if int(payload.get("metric_schema_version", 0) or 0) != 3:
        raise ValueError(f"Paired inputs require metric schema v3: {metrics_path}")
    expected = payload.get("output_integrity", {}).get("per_example_csv_sha256")
    actual = sha256_file(path)
    if not expected or expected != actual:
        raise ValueError(
            f"Paired per-example CSV is missing a verified metrics hash: {path}"
        )
    family = str(payload.get("result_family", ""))
    completion_name = (
        "ranking_config.json"
        if family == "candidate_ranking"
        else "evaluation_status.json"
    )
    completion_path = path.parent / completion_name
    if not completion_path.is_file():
        raise FileNotFoundError(completion_path)
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if (
        completion.get("completed") is not True
        or completion.get("metrics_json_sha256") != sha256_file(metrics_path)
    ):
        raise ValueError(f"Paired input completion/hash check failed: {path}")
    return {
        "per_example_path": str(path),
        "per_example_sha256": actual,
        "metrics_path": str(metrics_path),
        "metrics_sha256": sha256_file(metrics_path),
    }


def percentile(values: Sequence[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return float(values[low])
    weight = position - low
    return float(values[low] * (1 - weight) + values[high] * weight)


def infer_default_metrics(sample_path: Path) -> List[str]:
    rows = read_csv(sample_path)
    fields = set(next(iter(rows.values())))
    if set(RANKING_DEFAULTS).issubset(fields):
        return RANKING_DEFAULTS
    if set(GENERATION_DEFAULTS).issubset(fields):
        return GENERATION_DEFAULTS
    raise ValueError("Cannot infer result family; pass one or more --metric arguments")


def paired_differences(
    baseline: Mapping[int, Path],
    method: Mapping[int, Path],
    metrics: Sequence[str],
    allow_training_k_mismatch: bool = False,
) -> Dict[int, Dict[str, object]]:
    if set(baseline) != set(method):
        raise ValueError(f"Seeds do not match: baseline={sorted(baseline)}, method={sorted(method)}")
    output: Dict[int, Dict[str, object]] = {}
    reference_ids: List[str] | None = None
    reference_clusters: List[str] | None = None
    baseline_checkpoints: Dict[str, int] = {}
    method_checkpoints: Dict[str, int] = {}
    all_checkpoints: Dict[str, Tuple[str, int]] = {}
    for seed in sorted(baseline):
        if baseline[seed] == method[seed]:
            raise ValueError(
                f"Seed {seed}: baseline and method point to the same per-example file"
            )
        left, right = read_csv(baseline[seed]), read_csv(method[seed])
        left_provenance = file_provenance(left, baseline[seed])
        right_provenance = file_provenance(right, method[seed])
        shared_fields = [
            field for field in PROVENANCE_FIELDS
            if field
            not in {
                "policy_adapter_sha256",
                "policy_training_run_sha256",
                "policy_manifest_sha256",
                "experimental_training_signature_sha256",
                "binding_strength",
                "training_family",
                "training_neg_num",
                "training_control_signature_sha256",
            }
        ]
        if any(left_provenance[field] != right_provenance[field] for field in shared_fields):
            differences_in = {
                key: (left_provenance[key], right_provenance[key])
                for key in shared_fields
                if left_provenance[key] != right_provenance[key]
            }
            raise ValueError(
                f"Seed {seed}: baseline/method protocol provenance differs: "
                f"{differences_in}"
            )
        if int(left_provenance["training_seed"]) != seed:
            raise ValueError(
                f"Seed mapping {seed} disagrees with per-example training_seed="
                f"{left_provenance['training_seed']}"
            )
        if left_provenance["policy_adapter_sha256"] == right_provenance[
            "policy_adapter_sha256"
        ]:
            raise ValueError(
                f"Seed {seed}: baseline and method resolve to the same policy adapter"
            )
        if (
            left_provenance["training_family"] == "preference"
            and right_provenance["training_family"] == "preference"
            and left_provenance["training_control_signature_sha256"]
            != right_provenance["training_control_signature_sha256"]
        ):
            raise ValueError(
                f"Seed {seed}: preference arms differ in non-objective training controls"
            )
        if (
            left_provenance["training_family"] == "preference"
            and right_provenance["training_family"] == "preference"
            and left_provenance["training_neg_num"]
            != right_provenance["training_neg_num"]
            and not allow_training_k_mismatch
        ):
            raise ValueError(
                f"Seed {seed}: preference arms use different training K "
                f"({left_provenance['training_neg_num']} vs "
                f"{right_provenance['training_neg_num']}). Use the explicit "
                "diagnostic override only for a declared cross-K analysis."
            )
        if left_provenance["formal_evaluation_eligible"].casefold() not in {
            "true", "1"
        }:
            raise ValueError("Paper paired comparison rejects smoke/subset evaluations")
        if int(left_provenance["n_evaluated_examples"]) != int(
            left_provenance["n_full_split_examples"]
        ):
            raise ValueError("Paired input does not cover the full frozen split")
        for arm, provenance, seen in (
            ("baseline", left_provenance, baseline_checkpoints),
            ("method", right_provenance, method_checkpoints),
        ):
            checkpoint = provenance["policy_adapter_sha256"]
            previous_unit = all_checkpoints.get(checkpoint)
            if previous_unit is not None and previous_unit != (arm, seed):
                raise ValueError(
                    "One policy adapter checkpoint is reused across paired experimental "
                    f"units: first={previous_unit}, repeated={(arm, seed)}; this is "
                    "pseudoreplication"
                )
            all_checkpoints[checkpoint] = (arm, seed)
            if checkpoint in seen and seen[checkpoint] != seed:
                raise ValueError(
                    f"{arm} reuses one policy adapter checkpoint for training seeds "
                    f"{seen[checkpoint]} and {seed}; this is pseudoreplication"
                )
            seen[checkpoint] = seed
        if set(left) != set(right):
            raise ValueError(f"Seed {seed}: example IDs do not match")
        ids = sorted(left)
        clusters = []
        for example_id in ids:
            left_user = str(left[example_id].get("user_id", "")).strip() or example_id
            right_user = str(right[example_id].get("user_id", "")).strip() or example_id
            if left_user != right_user:
                raise ValueError(f"Seed {seed}, ID {example_id}: user_id does not match")
            clusters.append(left_user)
        if reference_ids is None:
            reference_ids = ids
            reference_clusters = clusters
        elif ids != reference_ids or clusters != reference_clusters:
            raise ValueError(
                "All training seeds must evaluate the same frozen IDs and matched "
                "user clusters for the crossed paired design"
            )
        differences: Dict[str, List[float]] = {}
        for metric in metrics:
            if any(metric not in left[key] or metric not in right[key] for key in ids):
                raise ValueError(f"Seed {seed}: missing metric {metric!r}")
            values = [
                float(right[key][metric]) - float(left[key][metric]) for key in ids
            ]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Seed {seed}: metric {metric!r} contains NaN or infinity")
            differences[metric] = values
        paired_provenance = dict(left_provenance)
        paired_provenance["baseline_policy_adapter_sha256"] = left_provenance[
            "policy_adapter_sha256"
        ]
        paired_provenance["method_policy_adapter_sha256"] = right_provenance[
            "policy_adapter_sha256"
        ]
        paired_provenance["baseline_policy_training_run_sha256"] = left_provenance[
            "policy_training_run_sha256"
        ]
        paired_provenance["method_policy_training_run_sha256"] = right_provenance[
            "policy_training_run_sha256"
        ]
        paired_provenance["baseline_policy_manifest_sha256"] = left_provenance[
            "policy_manifest_sha256"
        ]
        paired_provenance["method_policy_manifest_sha256"] = right_provenance[
            "policy_manifest_sha256"
        ]
        paired_provenance[
            "baseline_experimental_training_signature_sha256"
        ] = left_provenance["experimental_training_signature_sha256"]
        paired_provenance[
            "method_experimental_training_signature_sha256"
        ] = right_provenance["experimental_training_signature_sha256"]
        paired_provenance["baseline_binding_strength"] = left_provenance[
            "binding_strength"
        ]
        paired_provenance["method_binding_strength"] = right_provenance[
            "binding_strength"
        ]
        paired_provenance["baseline_training_family"] = left_provenance[
            "training_family"
        ]
        paired_provenance["method_training_family"] = right_provenance[
            "training_family"
        ]
        paired_provenance["baseline_training_neg_num"] = left_provenance[
            "training_neg_num"
        ]
        paired_provenance["method_training_neg_num"] = right_provenance[
            "training_neg_num"
        ]
        paired_provenance["training_k_comparison"] = (
            "cross_k_diagnostic_explicitly_allowed"
            if left_provenance["training_neg_num"]
            != right_provenance["training_neg_num"]
            else "matched_training_k"
        )
        paired_provenance["baseline_training_control_signature_sha256"] = (
            left_provenance["training_control_signature_sha256"]
        )
        paired_provenance["method_training_control_signature_sha256"] = (
            right_provenance["training_control_signature_sha256"]
        )
        output[seed] = {
            "ids": ids,
            "clusters": clusters,
            "metrics": differences,
            "provenance": paired_provenance,
        }
    comparable_fields = [
        field
        for field in PROVENANCE_FIELDS
        if field
        not in {
            "evaluation_seed",
            "generation_seed",
            "training_seed",
            "policy_adapter_sha256",
            "policy_training_run_sha256",
            "policy_manifest_sha256",
            "experimental_training_signature_sha256",
            "binding_strength",
            "training_control_signature_sha256",
            "training_neg_num",
            "sft_initialization_adapter_sha256",
            "sft_initialization_training_seed",
        }
    ]
    for field in comparable_fields:
        values = {
            str(output[seed]["provenance"][field]) for seed in sorted(output)
        }
        if len(values) != 1:
            raise ValueError(
                f"Paired seeds mix incompatible {field!r} provenance: {sorted(values)}"
            )
    for arm_field in (
        "baseline_experimental_training_signature_sha256",
        "method_experimental_training_signature_sha256",
        "baseline_binding_strength",
        "method_binding_strength",
        "baseline_training_family",
        "method_training_family",
        "baseline_training_neg_num",
        "method_training_neg_num",
        "training_k_comparison",
        "baseline_training_control_signature_sha256",
        "method_training_control_signature_sha256",
    ):
        values = {
            str(output[seed]["provenance"][arm_field]) for seed in sorted(output)
        }
        if len(values) != 1:
            raise ValueError(
                f"Paired seeds mix incompatible {arm_field!r}: {sorted(values)}"
            )
    initialization_hashes = {
        str(output[seed]["provenance"]["sft_initialization_adapter_sha256"])
        for seed in sorted(output)
    }
    initialization_seeds = {
        seed: int(
            output[seed]["provenance"]["sft_initialization_training_seed"]
        )
        for seed in sorted(output)
    }
    if len(initialization_hashes) == 1:
        initialization_design = "fixed_shared_sft_initialization_across_policy_seeds"
    elif all(initialization_seeds[seed] == seed for seed in sorted(output)):
        initialization_design = "seed_matched_sft_initialization"
    else:
        raise ValueError(
            "SFT initializations vary across policy seeds but are not seed-matched; "
            "this silently mixes fixed and independent-initialization designs"
        )
    for seed in output:
        output[seed]["provenance"]["sft_initialization_design"] = (
            initialization_design
        )
    return output


def _cluster_arrays(
    payload: Mapping[str, object],
    metrics: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    clusters = payload["clusters"]
    metric_values = payload["metrics"]
    assert isinstance(clusters, list) and isinstance(metric_values, dict)
    index: Dict[str, int] = {}
    sums: List[np.ndarray] = []
    counts: List[int] = []
    matrix = np.asarray([metric_values[metric] for metric in metrics], dtype=np.float64).T
    for row, cluster in enumerate(clusters):
        if cluster not in index:
            index[cluster] = len(sums)
            sums.append(np.zeros(len(metrics), dtype=np.float64))
            counts.append(0)
        group = index[cluster]
        sums[group] += matrix[row]
        counts[group] += 1
    return np.stack(sums), np.asarray(counts, dtype=np.int64)


def hierarchical_bootstrap_all(
    differences: Mapping[int, Mapping[str, object]],
    metrics: Sequence[str],
    samples: int,
    seed: int,
) -> np.ndarray:
    """Crossed seed x matched-user bootstrap, vectorized over metrics.

    Every method/seed run is evaluated on the same frozen users.  One shared
    user-cluster resample is therefore applied to every selected training seed
    in a draw; independently resampling users inside each seed would destroy
    the cross-seed pairing and understate uncertainty.
    """

    rng = np.random.default_rng(seed)
    seeds = sorted(differences)
    arrays = [_cluster_arrays(differences[seed_value], metrics) for seed_value in seeds]
    if samples <= 0 or not seeds:
        raise ValueError("Crossed bootstrap requires positive samples and at least one seed")
    reference_counts = arrays[0][1]
    if any(
        not np.array_equal(group_counts, reference_counts)
        for _, group_counts in arrays[1:]
    ):
        raise ValueError(
            "User-cluster membership/counts differ across training seeds; crossed "
            "bootstrap is not valid"
        )
    draws = np.zeros((samples, len(metrics)), dtype=np.float64)
    n_groups = len(reference_counts)
    batch_size = 64
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        size = stop - start
        selected_seeds = rng.integers(
            0, len(seeds), size=(size, len(seeds))
        )
        sampled_users = rng.integers(0, n_groups, size=(size, n_groups))
        user_weights = np.zeros((size, n_groups), dtype=np.int32)
        np.add.at(
            user_weights,
            (
                np.repeat(np.arange(size), n_groups),
                sampled_users.reshape(-1),
            ),
            1,
        )
        denominators = user_weights @ reference_counts
        batch_draws = np.zeros((size, len(metrics)), dtype=np.float64)
        for slot in range(len(seeds)):
            chosen = selected_seeds[:, slot]
            for seed_index, (group_sums, _group_counts) in enumerate(arrays):
                positions = np.flatnonzero(chosen == seed_index)
                if not len(positions):
                    continue
                batch_draws[positions] += (
                    (user_weights[positions] @ group_sums)
                    / denominators[positions, None]
                    / len(seeds)
                )
        draws[start:stop] = batch_draws
    return draws


def holm_adjust(raw: Mapping[str, float]) -> Dict[str, float]:
    ordered = sorted(raw, key=raw.get)
    adjusted: Dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, metric in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * raw[metric]))
        adjusted[metric] = running
    return adjusted


def paired_seed_sign_flip_pvalues(
    seed_metric_deltas: np.ndarray,
    samples: int,
    seed: int,
) -> Tuple[np.ndarray, str, int]:
    """Two-sided paired randomization test at the training-seed unit.

    Evaluation users are resampled for the confidence interval, but the
    training method is assigned at the run/seed level.  Sign-flipping users
    would therefore create pseudoreplication.  With the usual five seeds all
    2^5 assignments are enumerated exactly.
    """

    if seed_metric_deltas.ndim != 2 or seed_metric_deltas.shape[0] <= 0:
        raise ValueError("Need a non-empty [seed, metric] delta matrix")
    n_seeds, n_metrics = seed_metric_deltas.shape
    observed = np.abs(seed_metric_deltas.mean(axis=0))
    if n_seeds <= 20:
        n_assignments = 1 << n_seeds
        counts = np.zeros(n_metrics, dtype=np.int64)
        batch_size = 65536
        bit_positions = np.arange(n_seeds, dtype=np.uint64)
        for start in range(0, n_assignments, batch_size):
            stop = min(start + batch_size, n_assignments)
            assignments = np.arange(start, stop, dtype=np.uint64)[:, None]
            signs = 1.0 - 2.0 * ((assignments >> bit_positions) & 1).astype(np.float64)
            statistics = np.abs((signs @ seed_metric_deltas) / n_seeds)
            counts += (statistics >= observed[None, :] - 1e-15).sum(axis=0)
        return counts / n_assignments, "exact paired seed-level sign-flip", n_assignments
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, n_seeds))
    statistics = np.abs((signs @ seed_metric_deltas) / n_seeds)
    counts = (statistics >= observed[None, :] - 1e-15).sum(axis=0)
    return (
        (counts + 1) / (samples + 1),
        "Monte Carlo paired seed-level sign-flip",
        samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--baseline", action="append", required=True, type=parse_seed_path)
    parser.add_argument("--method", action="append", required=True, type=parse_seed_path)
    parser.add_argument("--metric", action="append", dest="metrics", default=[])
    parser.add_argument("--bootstrap_samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument(
        "--noninferiority_metric",
        default="",
        help="Defaults to ndcg_at_10 for candidate-ranking comparisons; empty disables it otherwise.",
    )
    parser.add_argument("--noninferiority_margin", type=float, default=-0.01)
    parser.add_argument(
        "--noninferiority_direction",
        choices=["higher", "lower"],
        default="higher",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--allow_training_k_mismatch",
        action="store_true",
        help=(
            "Allow preference arms with different K only for an explicitly labeled "
            "cross-K diagnostic; default mechanism comparisons require matched K."
        ),
    )
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    baseline, method = dict(args.baseline), dict(args.method)
    if len(baseline) != len(args.baseline) or len(method) != len(args.method):
        raise ValueError("A seed was provided more than once")
    metrics = args.metrics or infer_default_metrics(next(iter(baseline.values())))
    verified_inputs = {
        "baseline": {
            str(seed): verify_per_example_file(path)
            for seed, path in sorted(baseline.items())
        },
        "method": {
            str(seed): verify_per_example_file(path)
            for seed, path in sorted(method.items())
        },
    }
    noninferiority_metric = args.noninferiority_metric or (
        "ndcg_at_10" if "ndcg_at_10" in metrics else ""
    )
    if noninferiority_metric and noninferiority_metric not in metrics:
        raise ValueError("noninferiority_metric must be included in the compared metrics")
    differences = paired_differences(
        baseline,
        method,
        metrics,
        allow_training_k_mismatch=args.allow_training_k_mismatch,
    )
    all_draws = hierarchical_bootstrap_all(
        differences, metrics, args.bootstrap_samples, args.seed
    )
    per_seed_matrix = np.asarray(
        [
            [
                mean(differences[seed_value]["metrics"][metric])
                for metric in metrics
            ]
            for seed_value in sorted(differences)
        ],
        dtype=np.float64,
    )
    p_values, p_method, p_assignments = paired_seed_sign_flip_pvalues(
        per_seed_matrix, args.bootstrap_samples, args.seed + 1
    )
    raw_p = {metric: float(p_values[index]) for index, metric in enumerate(metrics)}
    results = {}
    for index, metric in enumerate(metrics):
        per_seed = []
        for seed in sorted(differences):
            metric_values = differences[seed]["metrics"]
            assert isinstance(metric_values, dict)
            per_seed.append(mean(metric_values[metric]))
        draws = all_draws[:, index].tolist()
        entry = {
            "direction": "method_minus_baseline",
            "mean_delta": mean(per_seed),
            "seed_sd": stdev(per_seed) if len(per_seed) > 1 else None,
            "ci95_low": percentile(draws, 0.025),
            "ci95_high": percentile(draws, 0.975),
            "p_two_sided_paired_seed_sign_flip": raw_p[metric],
            "per_seed_delta": dict(zip(map(str, sorted(differences)), per_seed)),
        }
        if metric == noninferiority_metric:
            entry["noninferiority_margin"] = args.noninferiority_margin
            entry["noninferiority_direction"] = args.noninferiority_direction
            entry["noninferior_by_ci"] = (
                entry["ci95_low"] > args.noninferiority_margin
                if args.noninferiority_direction == "higher"
                else entry["ci95_high"] < args.noninferiority_margin
            )
        results[metric] = entry
    adjusted = holm_adjust(raw_p)
    for metric in metrics:
        results[metric]["p_holm_paired_seed_sign_flip"] = adjusted[metric]
    n_user_clusters = {
        str(seed): len(set(differences[seed]["clusters"])) for seed in differences
    }
    payload = {
        "design": (
            "paired crossed bootstrap: resample training seeds and one shared set "
            "of matched user clusters per draw"
        ),
        "n_seeds": len(differences),
        "n_user_clusters_per_seed": n_user_clusters,
        "paired_protocol_provenance_per_seed": {
            str(seed): differences[seed]["provenance"] for seed in sorted(differences)
        },
        "input_files": verified_inputs,
        "bootstrap_samples": args.bootstrap_samples,
        "p_value_method": p_method,
        "p_value_assignments": p_assignments,
        "p_value_experimental_unit": "matched training seed",
        "holm_family": metrics,
        "training_k_mismatch_override": args.allow_training_k_mismatch,
        "noninferiority_metric": noninferiority_metric or None,
        "metrics": results,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
