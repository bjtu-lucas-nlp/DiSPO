import math
import json
from pathlib import Path

from dehallucination_sdpo.data import sha256_file
from scripts.calibrate_slate_mass import bind_ranking_source, summarize


def test_v2_mass_calibration_distinguishes_empirical_risk_and_jensen_bound():
    records = []
    for index, total_mass in enumerate((0.8, 0.5)):
        records.append(
            {
                "id": f"validation-{index}",
                "candidate_scores": [
                    {
                        "title": f"item-{candidate}",
                        "policy_logp_sum_including_eos": math.log(total_mass / 20),
                    }
                    for candidate in range(20)
                ],
            }
        )
    result = summarize(records)
    assert math.isclose(result["mean_exact_outside_slate_risk"], 0.35, abs_tol=1e-12)
    assert math.isclose(
        result["mean_mass_nll_nats"], 0.4581453659370775, abs_tol=1e-12
    )
    assert math.isclose(
        result["jensen_risk_upper_bound_from_mean_nll"],
        0.3675444679663241,
        abs_tol=1e-12,
    )
    assert result["mean_exact_outside_slate_risk"] < result[
        "jensen_risk_upper_bound_from_mean_nll"
    ]


def test_v2_mass_calibration_requires_bound_prompt_slate_scoring(tmp_path: Path):
    candidate_scores = tmp_path / "candidate_scores.jsonl"
    candidate_scores.write_text("{}\n", encoding="utf-8")
    summary = {
        "n_examples": 1,
        "slate_size": 20,
        "min_slate_size": 19,
        "max_slate_size": 19,
        "slate_cardinality_mode": "per_example_full_prompt_slate",
        "slate_size_distribution": {"19": 1},
        "score_definition": "raw policy response total log-prob including EOS",
    }
    metrics = {
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "split": "validation",
        "formal_evaluation_eligible": True,
        "n_examples": 1,
        "dataset": "movielens",
        "policy_adapter_sha256": "a" * 64,
        "training_artifact_content_sha256": "b" * 64,
        "candidate_size_distribution": {"19": 1},
        "scoring_parameters": {
            "score": "response_total_logp_including_eos_without_length_normalization",
            "score_batching": "prompt_slate",
            "score_batch_size": 20,
            "score_batch_size_semantics": "maximum_prompt_slate_width",
            "prompt_slate_padding": (
                "chosen_copy_to_fixed_capacity_discarded_after_forward"
            ),
            "load_in_4bit": True,
        },
        "output_integrity": {
            "candidate_scores_jsonl_sha256": sha256_file(candidate_scores)
        },
    }
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    bound = bind_ranking_source(
        summary,
        candidate_scores_path=candidate_scores,
        metrics_path=metrics_path,
        slate_size=20,
    )
    assert bound["coherent_prompt_slate_scoring_verified"] is True
    broken = dict(metrics)
    broken["scoring_parameters"] = dict(metrics["scoring_parameters"])
    broken["scoring_parameters"]["score_batching"] = "flat"
    metrics_path.write_text(json.dumps(broken), encoding="utf-8")
    try:
        bind_ranking_source(
            summary,
            candidate_scores_path=candidate_scores,
            metrics_path=metrics_path,
            slate_size=20,
        )
    except ValueError as error:
        assert "prompt_slate" in str(error)
    else:
        raise AssertionError("Flat-batched calibration scores were accepted")

    undersized = dict(metrics)
    undersized["scoring_parameters"] = dict(metrics["scoring_parameters"])
    undersized["scoring_parameters"]["score_batch_size"] = 19
    metrics_path.write_text(json.dumps(undersized), encoding="utf-8")
    try:
        bind_ranking_source(
            summary,
            candidate_scores_path=candidate_scores,
            metrics_path=metrics_path,
            slate_size=20,
        )
    except ValueError as error:
        assert "capacity" in str(error)
    else:
        raise AssertionError("A 19-slot calibration forward was accepted")

    oversized = dict(metrics)
    oversized["scoring_parameters"] = dict(metrics["scoring_parameters"])
    oversized["scoring_parameters"]["score_batch_size"] = 21
    metrics_path.write_text(json.dumps(oversized), encoding="utf-8")
    try:
        bind_ranking_source(
            summary,
            candidate_scores_path=candidate_scores,
            metrics_path=metrics_path,
            slate_size=20,
        )
    except ValueError as error:
        assert "capacity" in str(error)
    else:
        raise AssertionError("A 21-slot calibration forward was accepted")


def test_v2_mass_calibration_accepts_mixed_19_20_full_slates():
    records = []
    for index, size in enumerate((19, 20)):
        records.append(
            {
                "id": f"validation-{index}",
                "candidate_scores": [
                    {
                        "title": f"item-{index}-{candidate}",
                        "policy_logp_sum_including_eos": math.log(0.8 / size),
                    }
                    for candidate in range(size)
                ],
            }
        )
    result = summarize(records, slate_size=20, min_slate_size=19)
    assert result["slate_size_distribution"] == {"19": 1, "20": 1}
    assert result["min_slate_size"] == 19
    assert result["max_slate_size"] == 20
    assert math.isclose(result["mean_mass_nll_nats"], -math.log(0.8), abs_tol=1e-12)
