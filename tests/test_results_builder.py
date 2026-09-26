import csv
import json
from pathlib import Path

from scripts.build_paper_results import (
    RANKING_METRICS,
    _method_label_matches,
    _training_method,
    aggregate,
    joined_ranking_greedy,
    load_runs,
    plot_first_exit,
    plot_k_robustness,
    sha256_file,
    sha256_json,
)


def test_training_objective_signature_maps_canonical_method_families():
    assert _training_method({"seed": 1}) == "sft"
    assert _training_method({"seed": 1, "resume_adapter": "sft"}) == "continued_sft"
    assert _training_method({"neg_num": 1}) == "dpo"
    assert _training_method({"neg_num": 3}) == "sdpo"
    assert _training_method({"neg_num": 3, "lambda_nll": 0.1}) == "chosen_nll"
    assert _training_method({"neg_num": 3, "lambda_floor": 0.1}) == "ref_floor"
    assert _training_method({
        "neg_num": 3, "lambda_support": 0.03, "support_source": "chosen_static",
    }) == "static_support"
    assert _training_method({
        "neg_num": 3,
        "lambda_support": 0.03,
        "support_source": "on_policy",
        "support_prefix_mode": "all_alive",
    }) == "dehall_sdpo"
    assert _training_method({
        "neg_num": 3,
        "lambda_support": 0.03,
        "support_source": "on_policy",
        "support_prefix_mode": "first_exit",
    }) == "dehall_first_exit"
    assert _method_label_matches("Softmax-DPO_k3", "sdpo")
    assert _method_label_matches("DeHallucination-SDPO_k3", "dehall_sdpo")


def ranking_run(scope: str, catalog_hash: str, protocol: str = "candidate_ranking"):
    row = {
        "selected": "1",
        "result_family": "candidate_ranking" if protocol == "candidate_ranking" else "free_generation",
        "protocol": protocol,
        "model": "Mistral-7B",
        "model_identifier": "/models/Mistral-7B-Instruct-v0.3",
        "base_model_identity_sha256": "b" * 64,
        "dataset": "movielens",
        "split": "test",
        "split_sha256": "split-hash",
        "evaluated_ids_sha256": "e" * 64,
        "n_full_split_examples": 100,
        "method": "sdpo",
        "seed": 1958,
        "training_seed": 1958,
        "policy_adapter_sha256": f"checkpoint-{catalog_hash}",
        "policy_training_run_sha256": f"run-{catalog_hash}",
        "policy_manifest_sha256": f"manifest-{catalog_hash}",
        "experimental_training_signature_sha256": "f" * 64,
        "binding_strength": "training_time_atomic",
        "training_family": "preference",
        "sft_initialization_adapter_sha256": "1" * 64,
        "sft_initialization_training_seed": 1958,
        "training_artifact_content_sha256": "2" * 64,
        "training_control_signature_sha256": "3" * 64,
        "train_neg_num": "3",
        "lambda_support": "0",
        "catalog_scope": scope,
        "catalog_sha256": catalog_hash,
        "generation_catalog_sha256": catalog_hash,
    }
    row.update({metric: 0.5 for metric in RANKING_METRICS})
    return row


def test_aggregation_never_merges_catalog_scopes_or_hashes():
    left = ranking_run("observed_union", "hash-a")
    right = ranking_run("authoritative", "hash-b")
    tables = aggregate(
        [left, right], "candidate_ranking", ["candidate_ranking"], RANKING_METRICS
    )
    assert len(tables) == 2
    assert {row["catalog_scope"] for row in tables} == {
        "observed_union", "authoritative",
    }


def test_join_reports_missing_pairs_and_single_k_does_not_draw(tmp_path: Path):
    ranking = ranking_run("observed_union", "hash-a")
    joined, report = joined_ranking_greedy([ranking])
    assert joined == []
    assert report["n_ranking_runs"] == 1 and len(report["only_ranking"]) == 1

    greedy = {
        **ranking,
        "result_family": "free_generation",
        "protocol": "free_greedy",
    }
    for mismatch in (
        {"policy_training_run_sha256": "different-run"},
        {"model_identifier": "/models/other"},
        {"base_model_identity_sha256": "0" * 64},
        {"split_sha256": "different-split"},
        {"evaluated_ids_sha256": "1" * 64},
    ):
        mismatched, mismatch_report = joined_ranking_greedy(
            [ranking, {**greedy, **mismatch}]
        )
        assert mismatched == []
        assert mismatch_report["n_joined_runs"] == 0

    synthetic_joined = [{
        **ranking,
        "greedy_strict_slate_violation_top1": 0.1,
        "ndcg_at_10": 0.5,
    }]
    plot_k_robustness(synthetic_joined, tmp_path)
    assert not (tmp_path / "fig_k_robustness.pdf").exists()


def test_registry_cannot_reuse_one_metrics_file_as_two_seeds(tmp_path: Path):
    run_dir = tmp_path / "ranking"
    run_dir.mkdir()
    per_example_path = run_dir / "per_example.csv"
    per_example_path.write_text("id\nx\n", encoding="utf-8")
    metrics_path = run_dir / "metrics.json"
    payload = {
        "metric_schema_version": 3,
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "seed": 1958,
        "training_seed": 1958,
        "evaluation_seed": 1958,
        "generation_seed": "not_applicable",
        "formal_evaluation_eligible": True,
        "n_examples": 1,
        "n_full_split_examples": 1,
        "n_evaluated_examples": 1,
        "evaluated_ids_sha256": sha256_json(["x"]),
        "experimental_training_signature_sha256": "f" * 64,
        "binding_strength": "training_time_atomic",
        "training_family": "preference",
        "sft_initialization_adapter_sha256": "1" * 64,
        "sft_initialization_training_seed": 1958,
        "training_artifact_content_sha256": "2" * 64,
        "training_control_signature_sha256": "3" * 64,
        "policy_adapter_sha256": "a" * 64,
        "policy_adapter_provenance": {
            "content_sha256": "a" * 64,
            "base_model_name_or_path": "/models/Mistral-7B-Instruct-v0.3",
        },
        "policy_training_run_provenance": {
            "found": True,
            "training_seed": 1958,
            "sha256": "b" * 64,
            "checkpoint_binding_verified": True,
            "policy_manifest_sha256": "c" * 64,
            "binding_strength": "training_time_atomic",
            "training_family": "preference",
            "sft_initialization_adapter_sha256": "1" * 64,
            "sft_initialization_training_seed": 1958,
            "training_artifact_content_sha256": "2" * 64,
            "training_control_signature_sha256": "3" * 64,
            "experimental_training_config": {"training_family": "preference"},
            "experimental_training_signature_sha256": "f" * 64,
            "missing_required_training_config_fields": [],
            "training_config": {
                "seed": 1958,
                "model_name": "/models/Mistral-7B-Instruct-v0.3",
                "artifact_dir": "/artifacts/movielens",
                "neg_num": 3,
                "lambda_nll": 0.0,
                "lambda_floor": 0.0,
                "lambda_support": 0.0,
                "support_source": "none",
            },
            "base_model_provenance": {
                "resolved_path": "/models/Mistral-7B-Instruct-v0.3",
                "identity_sha256": "d" * 64,
                "weight_content_hashed": True,
            },
        },
        "policy_training_compatibility": {
            "training_run_config_found": True,
            "token_budgets_verified": True,
            "artifact_path_verified": True,
            "artifact_content_identity_verified": True,
            "model_identifier_verified": True,
            "artifact_manifest_hash_verified": True,
            "artifact_content_hashes_verified": True,
            "all_training_artifact_content_hashes_verified": True,
            "base_model_identity_verified": True,
            "base_model_weight_content_verified": True,
            "adapter_base_model_binding_verified": True,
        },
        "input_integrity": {
            "all_training_artifact_content_hashes_stable": True,
        },
        "base_model_provenance": {
            "resolved_path": "/models/Mistral-7B-Instruct-v0.3",
            "identity_sha256": "d" * 64,
            "weight_content_hashed": True,
        },
        "model_name_resolved_or_identifier": "/models/Mistral-7B-Instruct-v0.3",
        "policy_run_config_sha256": "b" * 64,
        "dataset": "movielens",
        "split": "test",
        "split_sha256": "split-hash",
        "catalog_scope": "observed_union",
        "catalog_sha256": "hash-a",
        "scoring_parameters": {"score": "total_logp", "library": "test"},
        "metrics": {name: {"mean": 0.5} for name in RANKING_METRICS},
        "output_integrity": {
            "per_example_csv_sha256": sha256_file(per_example_path)
        },
    }
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "ranking_config.json").write_text(
        json.dumps({
            "completed": True,
            "metrics_json_sha256": sha256_file(metrics_path),
        }),
        encoding="utf-8",
    )
    base = {
        "selected": "1",
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "model": "Mistral-7B",
        "dataset": "movielens",
        "method": "sdpo",
        "train_neg_num": "3",
        "lambda_support": "0",
        "split": "test",
        "catalog_scope": "observed_union",
        "catalog_sha256": "hash-a",
        "metrics_json": str(metrics_path),
    }
    try:
        load_runs([{**base, "seed": "1958"}, {**base, "seed": "2027"}])
    except ValueError as error:
        assert "registered more than once" in str(error)
    else:
        raise AssertionError("One metrics file was counted as two training seeds")

    try:
        load_runs([{**base, "seed": "2027"}])
    except ValueError as error:
        assert "true training seed mismatch" in str(error)
    else:
        raise AssertionError("Registry seed overrode the checkpoint's training seed")

    for override, expected_text in (
        ({"model": "Llama-7B"}, "model label disagrees"),
        ({"train_neg_num": "1"}, "train_neg_num disagrees"),
        ({"lambda_support": "0.03"}, "lambda_support disagrees"),
        ({"method": "dehall_sdpo"}, "method disagrees"),
    ):
        try:
            load_runs([{**base, **override, "seed": "1958"}])
        except ValueError as error:
            assert expected_text in str(error)
        else:
            raise AssertionError(f"Registry mislabeling was accepted: {override}")

    payload["formal_evaluation_eligible"] = False
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "ranking_config.json").write_text(
        json.dumps({
            "completed": True,
            "metrics_json_sha256": sha256_file(metrics_path),
        }),
        encoding="utf-8",
    )
    try:
        load_runs([{**base, "seed": "1958"}])
    except ValueError as error:
        assert "smoke/subset" in str(error)
    else:
        raise AssertionError("A max_samples smoke subset entered the paper tables")


def test_aggregation_rejects_one_checkpoint_counted_as_two_training_seeds():
    left = ranking_run("observed_union", "hash-a")
    right = {**left, "seed": 2027, "training_seed": 2027}
    try:
        aggregate(
            [left, right],
            "candidate_ranking",
            ["candidate_ranking"],
            RANKING_METRICS,
        )
    except ValueError as error:
        assert "pseudoreplication" in str(error)
    else:
        raise AssertionError("One checkpoint was counted as two independent seeds")


def test_aggregation_rejects_mixed_training_signatures_across_seeds():
    left = ranking_run("observed_union", "hash-a")
    right = {
        **left,
        "seed": 2027,
        "training_seed": 2027,
        "policy_adapter_sha256": "different-checkpoint",
        "policy_training_run_sha256": "different-run",
        "policy_manifest_sha256": "different-manifest",
        "experimental_training_signature_sha256": "9" * 64,
    }
    try:
        aggregate(
            [left, right], "candidate_ranking", ["candidate_ranking"], RANKING_METRICS
        )
    except ValueError as error:
        assert "training configuration" in str(error)
    else:
        raise AssertionError("Different beta/LR/LoRA configurations were merged as seeds")


def test_registry_rejects_checkpoint_reuse_across_different_groups(tmp_path: Path):
    registry = []
    for seed, score_tag in ((1958, "score-a"), (2027, "score-b")):
        run_dir = tmp_path / str(seed)
        run_dir.mkdir()
        metrics_path = run_dir / "metrics.json"
        per_example_path = run_dir / "per_example.csv"
        per_example_path.write_text("id\nx\n", encoding="utf-8")
        adapter_hash = "a" * 64
        run_hash = ("b" if seed == 1958 else "c") * 64
        manifest_hash = ("d" if seed == 1958 else "e") * 64
        model_identity = "f" * 64
        payload = {
            "metric_schema_version": 3,
            "result_family": "candidate_ranking",
            "protocol": "candidate_ranking",
            "training_seed": seed,
            "evaluation_seed": seed,
            "generation_seed": "not_applicable",
            "formal_evaluation_eligible": True,
            "n_examples": 1,
            "n_full_split_examples": 1,
            "n_evaluated_examples": 1,
            "evaluated_ids_sha256": sha256_json(["x"]),
            "experimental_training_signature_sha256": "9" * 64,
            "binding_strength": "training_time_atomic",
            "training_family": "preference",
            "sft_initialization_adapter_sha256": "1" * 64,
            "sft_initialization_training_seed": 1958,
            "training_artifact_content_sha256": "2" * 64,
            "training_control_signature_sha256": "3" * 64,
            "policy_adapter_sha256": adapter_hash,
            "policy_adapter_provenance": {"content_sha256": adapter_hash},
            "policy_training_run_provenance": {
                "found": True,
                "training_seed": seed,
                "sha256": run_hash,
                "checkpoint_binding_verified": True,
                "policy_manifest_sha256": manifest_hash,
                "binding_strength": "training_time_atomic",
                "training_family": "preference",
                "sft_initialization_adapter_sha256": "1" * 64,
                "sft_initialization_training_seed": 1958,
                "training_artifact_content_sha256": "2" * 64,
                "training_control_signature_sha256": "3" * 64,
                "experimental_training_config": {"training_family": "preference"},
                "experimental_training_signature_sha256": "9" * 64,
                "missing_required_training_config_fields": [],
                "training_config": {
                    "seed": seed,
                    "model_name": "/models/Mistral-7B-Instruct-v0.3",
                    "artifact_dir": "/artifacts/movielens",
                    "neg_num": 3,
                    "lambda_nll": 0.0,
                    "lambda_floor": 0.0,
                    "lambda_support": 0.0,
                },
                "base_model_provenance": {
                    "resolved_path": "/models/Mistral-7B-Instruct-v0.3",
                    "identity_sha256": model_identity,
                    "weight_content_hashed": True,
                },
            },
            "policy_training_compatibility": {
                key: True
                for key in (
                    "training_run_config_found",
                    "token_budgets_verified",
                    "artifact_path_verified",
                    "artifact_content_identity_verified",
                    "model_identifier_verified",
                    "artifact_manifest_hash_verified",
                    "artifact_content_hashes_verified",
                    "all_training_artifact_content_hashes_verified",
                    "base_model_identity_verified",
                    "base_model_weight_content_verified",
                    "adapter_base_model_binding_verified",
                )
            },
            "input_integrity": {
                "all_training_artifact_content_hashes_stable": True,
            },
            "base_model_provenance": {
                "resolved_path": "/models/Mistral-7B-Instruct-v0.3",
                "identity_sha256": model_identity,
                "weight_content_hashed": True,
            },
            "model_name_resolved_or_identifier": "/models/Mistral-7B-Instruct-v0.3",
            "policy_run_config_sha256": run_hash,
            "dataset": "movielens",
            "split": "test",
            "split_sha256": "split-hash",
            "catalog_scope": "observed_union",
            "catalog_sha256": "catalog-hash",
            "scoring_parameters": {"score": score_tag},
            "metrics": {name: {"mean": 0.5} for name in RANKING_METRICS},
            "output_integrity": {
                "per_example_csv_sha256": sha256_file(per_example_path)
            },
        }
        metrics_path.write_text(json.dumps(payload), encoding="utf-8")
        (run_dir / "ranking_config.json").write_text(
            json.dumps(
                {
                    "completed": True,
                    "metrics_json_sha256": sha256_file(metrics_path),
                }
            ),
            encoding="utf-8",
        )
        registry.append(
            {
                "selected": "1",
                "result_family": "candidate_ranking",
                "protocol": "candidate_ranking",
                "model": "Mistral-7B",
                "dataset": "movielens",
                "method": "sdpo",
                "seed": str(seed),
                "train_neg_num": "3",
                "lambda_support": "0",
                "split": "test",
                "catalog_scope": "observed_union",
                "catalog_sha256": "catalog-hash",
                "metrics_json": str(metrics_path),
            }
        )
    try:
        load_runs(registry)
    except ValueError as error:
        assert "conflicting training identities" in str(error)
    else:
        raise AssertionError("Checkpoint reuse escaped through different groups")


def test_first_exit_plot_uses_bound_model_and_split_identity(tmp_path: Path):
    run_dir = tmp_path / "generation"
    run_dir.mkdir()
    per_example = run_dir / "per_example.csv"
    with per_example.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["decoding_signature", "first_exit_token_position_top1"],
        )
        writer.writeheader()
        writer.writerow({
            "decoding_signature": "greedy-signature",
            "first_exit_token_position_top1": "2",
        })
    metrics = run_dir / "metrics.json"
    metrics.write_text(
        json.dumps({
            "output_integrity": {"per_example_csv_sha256": sha256_file(per_example)},
            "generation_catalog_sha256": "catalog-hash",
            "split_sha256": "split-hash",
            "model_name_resolved_or_identifier": "/models/Mistral",
            "base_model_provenance": {
                "identity_sha256": "d" * 64,
                "weight_content_hashed": True,
            },
        }),
        encoding="utf-8",
    )
    registry = [{
        "selected": "1",
        "protocol": "free_greedy",
        "per_example_csv": str(per_example),
        "metrics_json": str(metrics),
        "model": "Mistral",
        "dataset": "movielens",
        "split": "test",
        "catalog_scope": "observed_union",
        "catalog_sha256": "catalog-hash",
        "method": "sdpo",
        "train_neg_num": "3",
        "lambda_support": "0",
    }]
    plot_first_exit(registry, tmp_path)
    assert (tmp_path / "fig_first_exit_cdf.pdf").is_file()
