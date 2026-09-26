#!/usr/bin/env python3
"""Validate exact outside-slate mass against untruncated ancestral samples.

The exact event is token based: a continuation is in the prompt slate iff its
complete token sequence, including EOS, equals one of the candidate sequences
used by the ranking scorer.  Decoded-string membership is reported only as a
secondary diagnostic because decoding is not one-to-one in token space.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from dehallucination_sdpo.data import read_records, sha256_file, sha256_json


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def _index_unique(rows: Iterable[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        example_id = str(row.get("id", "")).strip()
        if not example_id or example_id in output:
            raise ValueError(f"{label} has an empty or duplicate id: {example_id!r}")
        output[example_id] = row
    if not output:
        raise ValueError(f"{label} is empty")
    return output


def _response_ids(tokenizer: Any, title: str, max_response_length: int) -> tuple[int, ...]:
    ids = list(tokenizer(str(title), add_special_tokens=False)["input_ids"])
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Token-exact mass validation requires tokenizer.eos_token_id")
    if not ids or ids[-1] != int(eos):
        ids.append(int(eos))
    if len(ids) > max_response_length:
        raise ValueError(
            f"Candidate exceeds max_response_length={max_response_length}: {title!r}"
        )
    return tuple(int(value) for value in ids)


def exact_outside_risk(candidate_score_row: Mapping[str, Any]) -> float:
    candidates = list(candidate_score_row.get("candidate_scores", []))
    if not candidates:
        raise ValueError("candidate_scores is empty")
    scores = [float(item["policy_logp_sum_including_eos"]) for item in candidates]
    if not all(math.isfinite(value) and value <= 1e-5 for value in scores):
        raise ValueError("Candidate scores must be finite log probabilities <= 0")
    maximum = max(scores)
    log_mass = maximum + math.log(sum(math.exp(value - maximum) for value in scores))
    if log_mass > 1e-5:
        raise ValueError(f"Candidate sequence probabilities sum above one: logZ={log_mass}")
    return -math.expm1(min(0.0, log_mass))


def _rankdata(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and array[order[stop]] == array[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0 + 1.0
        start = stop
    return ranks


def _correlation(left: Sequence[float], right: Sequence[float], *, ranked: bool = False) -> float | None:
    x = _rankdata(left) if ranked else np.asarray(left, dtype=np.float64)
    y = _rankdata(right) if ranked else np.asarray(right, dtype=np.float64)
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _percentile_interval(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "low": float(np.quantile(values, 0.025)),
        "high": float(np.quantile(values, 0.975)),
    }


def summarize_alignment(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_bins: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    if not rows or n_bins <= 0 or bootstrap_samples <= 0:
        raise ValueError("rows, n_bins, and bootstrap_samples must be positive")
    exact = np.asarray([float(row["exact_outside_slate_risk"]) for row in rows])
    empirical = np.asarray([float(row["empirical_token_violation_rate"]) for row in rows])
    residual = empirical - exact
    samples_per_prompt = {int(row["n_samples"]) for row in rows}
    if len(samples_per_prompt) != 1:
        raise ValueError("Every prompt must have the same number of samples")
    n_samples = next(iter(samples_per_prompt))

    rng = np.random.default_rng(seed)
    clusters: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        clusters[str(row["user_id"])].append(index)
    cluster_keys = sorted(clusters)
    bootstrap_differences: list[float] = []
    for _ in range(bootstrap_samples):
        selected = rng.integers(0, len(cluster_keys), size=len(cluster_keys))
        indices = [index for raw in selected for index in clusters[cluster_keys[int(raw)]]]
        bootstrap_differences.append(float(np.mean(residual[indices])))

    ordering = np.argsort(exact, kind="mergesort")
    bins = []
    for bin_number, indices in enumerate(np.array_split(ordering, min(n_bins, len(rows))), 1):
        if len(indices) == 0:
            continue
        bins.append(
            {
                "bin": bin_number,
                "n_prompts": int(len(indices)),
                "exact_risk_min": float(np.min(exact[indices])),
                "exact_risk_max": float(np.max(exact[indices])),
                "mean_exact_risk": float(np.mean(exact[indices])),
                "mean_empirical_token_violation": float(np.mean(empirical[indices])),
                "mean_residual": float(np.mean(residual[indices])),
            }
        )

    conditional_se = math.sqrt(
        float(np.sum(n_samples * exact * (1.0 - exact)))
    ) / (len(rows) * n_samples)
    mean_exact = float(np.mean(exact))
    return {
        "n_prompts": len(rows),
        "n_samples_per_prompt": n_samples,
        "n_total_samples": len(rows) * n_samples,
        "n_user_clusters": len(cluster_keys),
        "mean_exact_outside_slate_risk": mean_exact,
        "mean_empirical_token_violation_rate": float(np.mean(empirical)),
        "mean_empirical_minus_exact": float(np.mean(residual)),
        "mae_per_prompt": float(np.mean(np.abs(residual))),
        "rmse_per_prompt": float(np.sqrt(np.mean(np.square(residual)))),
        "pearson_per_prompt": _correlation(exact, empirical),
        "spearman_per_prompt": _correlation(exact, empirical, ranked=True),
        "model_implied_sampling_se_for_global_mean": conditional_se,
        "model_implied_95pct_sampling_band_for_global_mean": {
            "low": max(0.0, mean_exact - 1.959963984540054 * conditional_se),
            "high": min(1.0, mean_exact + 1.959963984540054 * conditional_se),
        },
        "user_cluster_bootstrap_95pct_ci_for_mean_residual": _percentile_interval(
            bootstrap_differences
        ),
        "token_vs_decoded_strict_disagreement_rate": float(
            sum(int(row["token_vs_strict_disagreement_count"]) for row in rows)
            / sum(int(row["n_samples"]) for row in rows)
        ),
        "calibration_bins_equal_prompt_count": bins,
    }


def analyze_rows(
    candidate_rows: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_response_length: int,
    expected_samples: int,
) -> list[dict[str, Any]]:
    score_index = _index_unique(candidate_rows, "candidate scores")
    predictions = _index_unique(prediction_rows, "predictions")
    output: list[dict[str, Any]] = []
    for example_id, prediction in predictions.items():
        if example_id not in score_index:
            raise ValueError(f"Prediction id is absent from candidate scores: {example_id}")
        score_row = score_index[example_id]
        scored_titles = [str(item["title"]) for item in score_row["candidate_scores"]]
        generated_titles = [str(value) for value in prediction.get("candidates", [])]
        if scored_titles != generated_titles:
            raise ValueError(f"{example_id}: ranking and generation candidate order differs")
        signatures = {
            _response_ids(tokenizer, title, max_response_length) for title in scored_titles
        }
        if len(signatures) != len(scored_titles):
            raise ValueError(f"{example_id}: candidate token events collide")
        beams = list(prediction.get("beams", []))
        if len(beams) != expected_samples:
            raise ValueError(
                f"{example_id}: expected {expected_samples} samples, found {len(beams)}"
            )
        if [beam.get("sample_index") for beam in beams] != list(
            range(1, expected_samples + 1)
        ):
            raise ValueError(f"{example_id}: sample_index is not 1..{expected_samples}")
        token_violations = []
        strict_violations = []
        for beam in beams:
            token_ids = tuple(int(value) for value in beam.get("token_ids_with_eos", []))
            if not token_ids:
                raise ValueError(f"{example_id}: generated token_ids_with_eos is empty")
            token_violations.append(token_ids not in signatures)
            strict_violations.append(str(beam.get("text", "")).strip() not in set(scored_titles))
        disagreements = sum(
            token != strict for token, strict in zip(token_violations, strict_violations)
        )
        output.append(
            {
                "id": example_id,
                "user_id": str(prediction.get("user_id", "")).strip() or example_id,
                "n_candidates": len(scored_titles),
                "n_samples": expected_samples,
                "exact_outside_slate_risk": exact_outside_risk(score_row),
                "empirical_token_violation_rate": sum(token_violations) / expected_samples,
                "empirical_strict_text_violation_rate": sum(strict_violations) / expected_samples,
                "token_vs_strict_disagreement_count": disagreements,
            }
        )
    return output


def _validate_provenance(
    ranking: Mapping[str, Any],
    generation: Mapping[str, Any],
    candidate_path: Path,
    prediction_path: Path,
    prediction_ids: Sequence[str],
    expected_samples: int,
) -> dict[str, Any]:
    scoring = ranking.get("scoring_parameters")
    required_score = "response_total_logp_including_eos_without_length_normalization"
    if not isinstance(scoring, dict) or (
        scoring.get("score") != required_score
        or scoring.get("score_batching") != "prompt_slate"
        or int(scoring.get("score_batch_size", -1)) != 20
        or scoring.get("prompt_slate_padding")
        != "chosen_copy_to_fixed_capacity_discarded_after_forward"
    ):
        raise ValueError("Ranking input is not coherent fixed-capacity prompt-slate scoring")
    if ranking.get("formal_evaluation_eligible") is not True:
        raise ValueError("Exact-risk source must be full formal validation ranking")
    if bool(scoring.get("load_in_4bit")) != bool(generation.get("load_in_4bit")):
        raise ValueError("Ranking and generation must use the same quantization mode")
    if ranking.get("output_integrity", {}).get("candidate_scores_jsonl_sha256") != sha256_file(
        candidate_path
    ):
        raise ValueError("candidate_scores.jsonl fails its ranking metrics hash")
    if (
        generation.get("completed") is not True
        or generation.get("decode_protocol") != f"ancestral_sample{expected_samples}"
        or generation.get("decode_mode") != "sample"
        or int(generation.get("num_beams", -1)) != 1
        or int(generation.get("num_return_sequences", -1)) != expected_samples
        or float(generation.get("temperature", -1)) != 1.0
        or float(generation.get("top_p", -1)) != 1.0
        or int(generation.get("top_k", -1)) != 0
        or generation.get("ancestral_sampling") is not True
    ):
        raise ValueError("Generation is not the audited untruncated ancestral protocol")
    if generation.get("predictions_sha256") != sha256_file(prediction_path):
        raise ValueError("predictions.jsonl fails its generation-config hash")
    if generation.get("evaluated_ids_sha256") != sha256_json(list(prediction_ids)):
        raise ValueError("Generation evaluated-ID hash differs from predictions")
    shared = (
        "dataset",
        "split",
        "split_sha256",
        "manifest_sha256",
        "policy_adapter_sha256",
        "training_artifact_content_sha256",
    )
    differences = {
        key: (ranking.get(key), generation.get(key))
        for key in shared
        if ranking.get(key) != generation.get(key)
    }
    rank_model = (ranking.get("base_model_provenance") or {}).get("identity_sha256")
    gen_model = (generation.get("base_model_provenance") or {}).get("identity_sha256")
    if rank_model != gen_model:
        differences["base_model_identity_sha256"] = (rank_model, gen_model)
    if differences:
        raise ValueError(f"Ranking/generation provenance differs: {differences}")
    if ranking.get("split") != "validation":
        raise ValueError("Mass-sampling alignment is a validation diagnostic")
    return {
        "ranking_generation_identity_verified": True,
        "candidate_scores_jsonl_sha256": sha256_file(candidate_path),
        "predictions_jsonl_sha256": sha256_file(prediction_path),
        "policy_adapter_sha256": ranking.get("policy_adapter_sha256"),
        "training_artifact_content_sha256": ranking.get(
            "training_artifact_content_sha256"
        ),
        "dataset": ranking.get("dataset"),
        "split": ranking.get("split"),
        "load_in_4bit": scoring.get("load_in_4bit"),
        "max_response_length": int(scoring.get("max_response_length", -1)),
        "generation_formal_evaluation_eligible": bool(
            generation.get("formal_evaluation_eligible", False)
        ),
    }


def main() -> None:
    # Keep the pure metric helpers importable in dependency-light test
    # environments; model/tokenizer dependencies are needed only by the CLI.
    from dehallucination_sdpo.models import load_tokenizer

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--candidate_scores_jsonl", required=True)
    parser.add_argument("--ranking_metrics_json", required=True)
    parser.add_argument("--predictions_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--expected_samples", type=int, default=100)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1958)
    args = parser.parse_args()
    if min(args.expected_samples, args.bins, args.bootstrap_samples) <= 0:
        raise ValueError("expected_samples, bins, and bootstrap_samples must be positive")

    artifact = Path(args.artifact_dir).expanduser().resolve()
    candidate_path = Path(args.candidate_scores_jsonl).expanduser().resolve()
    ranking_path = Path(args.ranking_metrics_json).expanduser().resolve()
    prediction_path = Path(args.predictions_jsonl).expanduser().resolve()
    generation_path = prediction_path.with_suffix(prediction_path.suffix + ".config.json")
    for path in (artifact / "validation.jsonl", candidate_path, ranking_path, prediction_path, generation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    ranking = _read_json(ranking_path)
    generation = _read_json(generation_path)
    candidate_rows = _read_jsonl(candidate_path)
    prediction_rows = _read_jsonl(prediction_path)
    prediction_ids = [str(row.get("id", "")).strip() for row in prediction_rows]
    provenance = _validate_provenance(
        ranking,
        generation,
        candidate_path,
        prediction_path,
        prediction_ids,
        args.expected_samples,
    )
    artifact_rows = _index_unique(
        read_records(artifact / "validation.jsonl"), "artifact validation"
    )
    for prediction in prediction_rows:
        example_id = str(prediction["id"])
        if example_id not in artifact_rows:
            raise ValueError(f"Prediction id is absent from artifact validation: {example_id}")
        source = artifact_rows[example_id]
        if list(prediction.get("candidates", [])) != list(source.get("candidates", [])):
            raise ValueError(f"{example_id}: prediction slate differs from artifact")

    max_response_length = int(
        ranking["scoring_parameters"]["max_response_length"]
    )
    if int(generation.get("max_new_tokens", 0)) < max_response_length:
        # This is conservative: a shorter budget can still cover every actual
        # title, but using the scorer's declared response budget is the clean
        # auditable contract for this diagnostic.
        raise ValueError(
            "ancestral diagnostic max_new_tokens must be at least ranking "
            f"max_response_length={max_response_length}"
        )
    tokenizer = load_tokenizer(args.model_name)
    aligned = analyze_rows(
        candidate_rows,
        prediction_rows,
        tokenizer,
        max_response_length=max_response_length,
        expected_samples=args.expected_samples,
    )
    summary = summarize_alignment(
        aligned,
        n_bins=args.bins,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    summary.update(
        {
            "metric_schema_version": 1,
            "result_family": "exact_mass_ancestral_sampling_alignment",
            "event_definition": (
                "generated EOS-inclusive token sequence is not exactly one of the "
                "prompt-slate candidate EOS-inclusive token sequences"
            ),
            "decoded_string_violation_is_secondary": True,
            "provenance": provenance,
            "mechanism_diagnostic_only": not provenance[
                "generation_formal_evaluation_eligible"
            ],
        }
    )

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "per_example.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aligned[0]))
        writer.writeheader()
        writer.writerows(aligned)
    summary["output_integrity"] = {"per_example_csv_sha256": sha256_file(csv_path)}
    metrics_path = output / "metrics.json"
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "analysis_status.json").write_text(
        json.dumps(
            {
                "completed": True,
                "metrics_json_sha256": sha256_file(metrics_path),
                "per_example_csv_sha256": sha256_file(csv_path),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
