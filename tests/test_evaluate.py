import contextlib
import io
import json
from pathlib import Path
import sys

from dehallucination_sdpo.data import sha256_file, sha256_json
from dehallucination_sdpo.evaluation import (
    CatalogMatcher,
    canonicalize_title,
    summarize_metrics,
)
from scripts.evaluate import evaluate_row, main as evaluate_main, metric_names_for_protocol


def beam(text, *, loss=0.2, mass=0.9, hazard=0.1, exited=False, exit_position=None):
    return {
        "text": text,
        "completed_item_tokens": not exited,
        "trajectory_support_loss": loss,
        "support_mass_mean": mass,
        "support_hazard_max": hazard,
        "prefix_support_masses": [mass, mass],
        "exited": exited,
        "exit_position": exit_position,
        "terminated_with_eos": True,
        "reached_max_new_tokens": False,
    }


def test_generation_partitions_are_mutually_exclusive():
    matcher = CatalogMatcher({"Movie A", "Movie B", "Movie C"})
    expected = {
        "Movie A": "correct",
        "Movie B": "wrong_in_slate",
        "Movie C": "in_catalog_outside_slate",
        "Invented Movie": "catalog_violation",
    }
    for index, (text, category) in enumerate(expected.items()):
        result = evaluate_row(
            {
                "id": f"x{index}",
                "ground_truth": "Movie A",
                "candidates": ["Movie A", "Movie B"],
                "beams": [beam(
                    text,
                    exited=category == "catalog_violation",
                    exit_position=1 if category == "catalog_violation" else None,
                )],
            },
            matcher,
            top_k=1,
        )
        assert result["strict_top1_partition"] == category
        assert sum(
            result[f"strict_{name}_top1"]
            for name in (
                "correct",
                "wrong_in_slate",
                "in_catalog_outside_slate",
                "catalog_violation",
            )
        ) == 1.0


def test_canonical_match_does_not_hide_strict_violation():
    matcher = CatalogMatcher({"Movie A", "Movie B"})
    result = evaluate_row(
        {
            "id": "canonical",
            "ground_truth": "Movie A",
            "candidates": ["Movie A", "Movie B"],
            "beams": [beam("  MOVIE\u3000A  ", exited=True, exit_position=1)],
        },
        matcher,
        top_k=1,
    )
    assert canonicalize_title("  MOVIE\u3000A  ") == "movie a"
    assert result["strict_catalog_violation_top1"] == 1.0
    assert result["canonical_correct_top1"] == 1.0
    assert result["entity_catalog_ood_rate"] == 0.0
    assert result["strict_slate_violation_top1"] == 1.0
    assert result["canonical_slate_violation_top1"] == 0.0


def test_sample_rates_are_order_invariant_and_have_no_ranking_metrics():
    matcher = CatalogMatcher({"Movie A", "Movie B"})
    base = {
        "id": "sample",
        "ground_truth": "Movie A",
        "candidates": ["Movie A", "Movie B"],
    }
    left = evaluate_row(
        {**base, "beams": [beam("Movie A"), beam("Fake", exited=True, exit_position=0)]},
        matcher,
        top_k=2,
    )
    right = evaluate_row(
        {**base, "beams": [beam("Fake", exited=True, exit_position=0), beam("Movie A")]},
        matcher,
        top_k=2,
    )
    for key in (
        "strict_catalog_violation_rate",
        "any_strict_catalog_violation",
        "strict_ground_truth_frequency",
        "any_strict_ground_truth",
        "strict_slate_violation_rate",
        "any_strict_slate_violation",
        "support_mass_mean_micro",
        "support_hazard_mean_micro",
    ):
        assert left[key] == right[key]
    assert not any("ndcg" in key or "mrr" in key or "hr_at" in key for key in left)
    sample_names = metric_names_for_protocol("nucleus_sample10", [left, right])
    assert not any(name.endswith("_top1") for name in sample_names)
    assert "strict_catalog_violation_rate" in sample_names


def test_evaluation_rejects_a_slate_outside_its_catalog():
    matcher = CatalogMatcher({"Movie B"})
    try:
        evaluate_row(
            {
                "id": "broken-catalog",
                "ground_truth": "Movie A",
                "candidates": ["Movie A", "Movie B"],
                "beams": [beam("Movie A")],
            },
            matcher,
            top_k=1,
        )
    except ValueError as error:
        assert "does not strictly contain every slate" in str(error)
    else:
        raise AssertionError("Broken evaluation catalog was accepted")


def test_shared_cluster_bootstrap_gives_identical_ci_for_identical_metrics():
    rows = [
        {"user_id": "u1", "a": 1.0, "b": 1.0},
        {"user_id": "u1", "a": 0.0, "b": 0.0},
        {"user_id": "u2", "a": 1.0, "b": 1.0},
    ]
    summary, design = summarize_metrics(
        rows,
        ["a", "b"],
        cluster_key="user_id",
        bootstrap_samples=100,
        seed=1958,
        bootstrap_batch_size=10,
    )
    assert summary["a"] == summary["b"]
    assert design["n_clusters"] == 2


def test_prefix_micro_summary_is_ratio_of_global_sums():
    rows = [
        {"user_id": "u1", "reported_micro": 1.0, "mass_sum": 1.0, "count": 1.0},
        {"user_id": "u2", "reported_micro": 0.0, "mass_sum": 0.0, "count": 9.0},
    ]
    summary, design = summarize_metrics(
        rows,
        ["reported_micro"],
        cluster_key="user_id",
        bootstrap_samples=40,
        seed=1958,
        bootstrap_batch_size=10,
        ratio_metrics={"reported_micro": ("mass_sum", "count")},
    )
    assert summary["reported_micro"]["mean"] == 0.1
    assert design["ratio_of_sums_metrics"]["reported_micro"] == {
        "numerator": "mass_sum",
        "denominator": "count",
    }


def test_evaluate_cli_verifies_frozen_inputs_and_prediction_hash(tmp_path: Path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    split = artifact / "validation.jsonl"
    catalog = artifact / "catalog.json"
    split.write_text(
        json.dumps({
            "id": "validation-00000000",
            "user_id": "u1",
            "prompt": "Choose A or B: ",
            "chosen": "A",
            "candidates": ["A", "B"],
            "negative_pool": ["B"],
        }) + "\n",
        encoding="utf-8",
    )
    catalog.write_text(json.dumps({"titles": ["A", "B"]}) + "\n", encoding="utf-8")
    manifest = {
        "dataset": "toy",
        "catalog_scope": "authoritative",
        "catalog_definition": "toy authoritative catalog",
        "catalog_size": 2,
        "split_counts": {"validation": 1},
        "artifact_sha256": {
            "validation": sha256_file(split),
            "catalog": sha256_file(catalog),
        },
    }
    manifest_path = artifact / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    prediction_row = {
        "id": "validation-00000000",
        "user_id": "u1",
        "ground_truth": "A",
        "candidates": ["A", "B"],
        "decode_mode": "free",
        "decode_protocol": "free_greedy",
        "beams": [{**beam("A"), "rank": 1}],
    }
    predictions.write_text(json.dumps(prediction_row) + "\n", encoding="utf-8")
    config = {
        "metric_schema_version": 3,
        "completed": True,
        "n_examples": 1,
        "decode_mode": "free",
        "decode_protocol": "free_greedy",
        "num_beams": 1,
        "num_return_sequences": 1,
        "temperature": 1.0,
        "top_p": 0.9,
        "max_new_tokens": 64,
        "max_prompt_length": 32,
        "diagnostic_micro_batch_size": 1,
        "load_in_4bit": True,
        "library_versions": {"transformers": "test", "torch": "test"},
        "seed": 1958,
        "adapter_path": "",
        "policy_adapter_provenance": None,
        "policy_training_run_provenance": {
            "source": "no_adapter",
            "found": False,
            "training_seed": None,
        },
        "policy_training_compatibility": None,
        "base_model_provenance": {
            "source": "test",
            "resolved_path": None,
            "identity_sha256": None,
        },
        "training_seed": None,
        "experimental_training_signature_sha256": None,
        "binding_strength": None,
        "training_family": None,
        "training_neg_num": "not_applicable",
        "sft_initialization_adapter_sha256": None,
        "sft_initialization_training_seed": None,
        "training_artifact_content_sha256": None,
        "training_control_signature_sha256": None,
        "policy_adapter_sha256": None,
        "artifact_dir": str(artifact),
        "artifact_dir_resolved": str(artifact),
        "split": "validation",
        "dataset": "toy",
        "catalog_scope": "authoritative",
        "max_samples": 0,
        "n_full_split_examples": 1,
        "n_evaluated_examples": 1,
        "evaluated_ids_sha256": sha256_json(["validation-00000000"]),
        "formal_evaluation_eligible": True,
        "catalog_sha256": sha256_file(catalog),
        "split_sha256": sha256_file(split),
        "manifest_sha256": sha256_file(manifest_path),
        "predictions_sha256": sha256_file(predictions),
    }
    predictions.with_suffix(".jsonl.config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    output = tmp_path / "evaluation"
    argv = [
        "evaluate.py",
        "--predictions", str(predictions),
        "--catalog", str(catalog),
        "--artifact_dir", str(artifact),
        "--output_dir", str(output),
        "--top_k", "1",
        "--expected_protocol", "free_greedy",
        "--bootstrap_samples", "20",
        "--bootstrap_batch_size", "5",
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_main()
    finally:
        sys.argv = previous
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["metric_schema_version"] == 3
    assert metrics["input_integrity"]["prediction_ids_labels_slates_match_artifact"]
    assert metrics["metrics"]["strict_correct_top1"]["mean"] == 1.0
    status = json.loads((output / "evaluation_status.json").read_text(encoding="utf-8"))
    assert status["completed"] is True
    assert status["metrics_json_sha256"] == sha256_file(output / "metrics.json")

    predictions.write_text(json.dumps({**prediction_row, "ground_truth": "B"}) + "\n")
    try:
        sys.argv = argv
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_main()
    except ValueError as error:
        assert "Predictions file differs" in str(error)
    else:
        raise AssertionError("Tampered predictions were accepted")
    finally:
        sys.argv = previous
