#!/usr/bin/env python3
"""Summarize exact prompt-slate mass from inference candidate_scores.jsonl.

Use this on the SFT validation ranking output before choosing the dual budget.
The script never length-normalizes and reads the same total response log-prob
(including EOS) used by inference and DeHall-SDPO v2.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from dehallucination_sdpo.data import sha256_file


def _logsumexp(values: Sequence[float]) -> float:
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize(
    records: Iterable[dict],
    slate_size: int = 20,
    min_slate_size: int | None = None,
) -> dict:
    if min_slate_size is None:
        min_slate_size = slate_size
    if min_slate_size < 2 or min_slate_size > slate_size:
        raise ValueError("min_slate_size must be between two and slate_size")
    losses = []
    risks = []
    seen_ids = set()
    cardinalities: Counter[int] = Counter()
    for line, record in enumerate(records, 1):
        example_id = str(record.get("id", "")).strip()
        if not example_id or example_id in seen_ids:
            raise ValueError(f"Line {line}: empty or duplicate id {example_id!r}")
        seen_ids.add(example_id)
        candidates = list(record.get("candidate_scores", []))
        if not min_slate_size <= len(candidates) <= slate_size:
            raise ValueError(
                f"{example_id}: expected {min_slate_size}..{slate_size} candidate "
                f"scores, found {len(candidates)}"
            )
        titles = [str(item.get("title", "")) for item in candidates]
        if any(not title for title in titles) or len(set(titles)) != len(candidates):
            raise ValueError(f"{example_id}: candidate titles are empty or duplicated")
        cardinalities[len(candidates)] += 1
        scores = [
            float(item["policy_logp_sum_including_eos"]) for item in candidates
        ]
        if not all(math.isfinite(value) and value <= 1e-5 for value in scores):
            raise ValueError(f"{example_id}: invalid raw sequence log-probability")
        log_mass = _logsumexp(scores)
        if log_mass > 1e-5:
            raise ValueError(
                f"{example_id}: slate log-mass exceeds zero ({log_mass}); "
                "check EOS, duplicate candidates, and scorer consistency"
            )
        log_mass = min(0.0, log_mass)
        losses.append(-log_mass)
        risks.append(-math.expm1(log_mass))
    if not losses:
        raise ValueError("candidate_scores input is empty")
    mean_loss = sum(losses) / len(losses)
    mean_risk = sum(risks) / len(risks)
    observed_sizes = sorted(cardinalities)
    return {
        "n_examples": len(losses),
        "slate_size": slate_size,
        "min_slate_size": min(observed_sizes),
        "max_slate_size": max(observed_sizes),
        "slate_size_capacity": slate_size,
        "slate_cardinality_mode": "per_example_full_prompt_slate",
        "slate_size_distribution": {
            str(size): cardinalities[size] for size in observed_sizes
        },
        "score_definition": "raw policy response total log-prob including EOS",
        "mean_mass_nll_nats": mean_loss,
        "mean_exact_outside_slate_risk": mean_risk,
        "jensen_risk_upper_bound_from_mean_nll": -math.expm1(-mean_loss),
        "mass_nll_quantiles_nats": {
            "p50": _quantile(losses, 0.50),
            "p90": _quantile(losses, 0.90),
            "p95": _quantile(losses, 0.95),
            "p99": _quantile(losses, 0.99),
            "max": max(losses),
        },
        "pre_registered_budget_options": {
            "preserve_sft_validation_mean_nll": mean_loss,
            "expected_risk_at_most_1pct_sufficient_budget": -math.log1p(-0.01),
            "expected_risk_at_most_5pct_sufficient_budget": -math.log1p(-0.05),
            "expected_risk_at_most_10pct_sufficient_budget": -math.log1p(-0.10),
        },
        "note": (
            "Choose the budget on validation before test evaluation. The risk targets "
            "are sufficient mean-NLL constraints, not empirical risk estimates."
        ),
    }


def bind_ranking_source(
    summary: dict,
    *,
    candidate_scores_path: Path,
    metrics_path: Path,
    slate_size: int,
) -> dict:
    """Verify that calibration scores came from one coherent prompt-slate pass."""

    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Exact-mass calibration requires the sibling ranking metrics: {metrics_path}"
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError(f"{metrics_path} must contain a JSON object")
    if metrics.get("result_family") != "candidate_ranking" or metrics.get(
        "protocol"
    ) != "candidate_ranking":
        raise ValueError("Calibration source is not a candidate-ranking result")
    if metrics.get("split") != "validation":
        raise ValueError("Mass-budget calibration must use validation, never test")
    if metrics.get("formal_evaluation_eligible") is not True:
        raise ValueError("Mass-budget calibration requires the full formal validation split")
    scoring = metrics.get("scoring_parameters")
    required_score = "response_total_logp_including_eos_without_length_normalization"
    if (
        not isinstance(scoring, dict)
        or scoring.get("score") != required_score
        or scoring.get("score_batching") != "prompt_slate"
        or int(scoring.get("score_batch_size", -1)) != int(slate_size)
        or scoring.get("score_batch_size_semantics")
        != "maximum_prompt_slate_width"
        or scoring.get("prompt_slate_padding")
        != "chosen_copy_to_fixed_capacity_discarded_after_forward"
    ):
        raise ValueError(
            "Exact-mass calibration requires raw EOS-inclusive scores with "
            "score_batching=prompt_slate and sufficient full-slate capacity"
        )
    if not isinstance(scoring.get("load_in_4bit"), bool):
        raise ValueError("Ranking metrics must record load_in_4bit as a boolean")
    source_sha = sha256_file(candidate_scores_path)
    output_integrity = metrics.get("output_integrity")
    if not isinstance(output_integrity, dict) or output_integrity.get(
        "candidate_scores_jsonl_sha256"
    ) != source_sha:
        raise ValueError("candidate_scores.jsonl does not match ranking metrics.json")
    if int(metrics.get("n_examples", -1)) != int(summary["n_examples"]):
        raise ValueError("Calibration record count differs from ranking metrics")
    if metrics.get("candidate_size_distribution") != summary.get(
        "slate_size_distribution"
    ):
        raise ValueError(
            "Calibration candidate-size distribution differs from ranking metrics"
        )
    policy_hash = str(metrics.get("policy_adapter_sha256") or "")
    artifact_hash = str(metrics.get("training_artifact_content_sha256") or "")
    if len(policy_hash) != 64 or len(artifact_hash) != 64:
        raise ValueError("Calibration source lacks bound policy/artifact content hashes")
    return {
        **summary,
        "coherent_prompt_slate_scoring_verified": True,
        "split": "validation",
        "dataset": metrics.get("dataset"),
        "policy_adapter_sha256": policy_hash,
        "training_artifact_content_sha256": artifact_hash,
        "load_in_4bit": bool(scoring.get("load_in_4bit")),
        "calibration_source": {
            "candidate_scores_jsonl": str(candidate_scores_path),
            "candidate_scores_jsonl_sha256": source_sha,
            "ranking_metrics_json": str(metrics_path),
            "ranking_metrics_json_sha256": sha256_file(metrics_path),
            "scoring_parameters": scoring,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--candidate_scores_jsonl", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument(
        "--ranking_metrics_json",
        default="",
        help="Defaults to metrics.json beside candidate_scores.jsonl",
    )
    parser.add_argument("--slate_size", type=int, default=20)
    parser.add_argument("--min_slate_size", type=int, default=19)
    args = parser.parse_args()
    source = Path(args.candidate_scores_jsonl).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    records = []
    with source.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            raw = raw.strip()
            if raw:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError(f"Line {line_number} is not a JSON object")
                records.append(value)
    summary = summarize(records, args.slate_size, args.min_slate_size)
    metrics_path = (
        Path(args.ranking_metrics_json).expanduser().resolve()
        if args.ranking_metrics_json
        else source.parent / "metrics.json"
    )
    payload = bind_ranking_source(
        summary,
        candidate_scores_path=source,
        metrics_path=metrics_path,
        slate_size=args.slate_size,
    )
    output = Path(args.output_json).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
