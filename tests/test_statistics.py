import csv
from pathlib import Path

import numpy as np

from scripts.paired_compare import (
    hierarchical_bootstrap_all,
    paired_differences,
    paired_seed_sign_flip_pvalues,
)


def test_exact_seed_sign_flip_uses_training_seed_as_experimental_unit():
    # Five consistently positive paired seed deltas have the smallest possible
    # two-sided exact p-value 2 / 2^5 = 0.0625.  A user-level test would
    # incorrectly manufacture a much smaller p-value from repeated test rows.
    deltas = np.asarray([[1.0], [1.0], [1.0], [1.0], [1.0]])
    p_values, method, assignments = paired_seed_sign_flip_pvalues(
        deltas, samples=1000, seed=1958
    )
    assert method.startswith("exact")
    assert assignments == 32
    assert p_values.tolist() == [0.0625]


def test_paired_compare_rejects_protocol_mismatch(tmp_path: Path):
    common = {
        "id": "x",
        "user_id": "u",
        "result_family": "free_generation",
        "dataset": "movielens",
        "split": "test",
        "catalog_scope": "observed_union",
        "catalog_sha256": "catalog-hash",
        "generation_catalog_sha256": "catalog-hash",
        "split_sha256": "split-hash",
        "evaluation_seed": "1958",
        "generation_seed": "1958",
        "training_seed": "1958",
        "experimental_training_signature_sha256": "baseline-signature",
        "binding_strength": "training_time_atomic",
        "training_family": "preference",
        "training_neg_num": "3",
        "sft_initialization_adapter_sha256": "sft-init-1958",
        "sft_initialization_training_seed": "1958",
        "training_artifact_content_sha256": "artifact-content",
        "training_control_signature_sha256": "preference-controls",
        "policy_adapter_sha256": "baseline-checkpoint",
        "policy_training_run_sha256": "baseline-run",
        "policy_manifest_sha256": "baseline-manifest",
        "base_model_identity_sha256": "base-model",
        "model_name": "Mistral-7B",
        "decoding_signature": "fixed",
        "evaluated_ids_sha256": "evaluated-ids",
        "n_full_split_examples": "1",
        "n_evaluated_examples": "1",
        "formal_evaluation_eligible": "True",
        "strict_catalog_violation_top1": "0",
    }
    paths = []
    for name, protocol in (("baseline", "free_greedy"), ("method", "free_beam10")):
        path = tmp_path / f"{name}.csv"
        row = {
            **common,
            "protocol": protocol,
            "policy_adapter_sha256": f"{name}-checkpoint",
            "policy_training_run_sha256": f"{name}-run",
            "policy_manifest_sha256": f"{name}-manifest",
            "experimental_training_signature_sha256": f"{name}-signature",
        }
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        paths.append(path)
    try:
        paired_differences(
            {1958: paths[0]},
            {1958: paths[1]},
            ["strict_catalog_violation_top1"],
        )
    except ValueError as error:
        assert "protocol provenance differs" in str(error)
    else:
        raise AssertionError("Greedy and beam outputs were silently paired")

    seeded_paths = []
    for name, generation_seed in (("baseline_seeded", "1958"), ("method_seeded", "2027")):
        path = tmp_path / f"{name}.csv"
        row = {
            **common,
            "protocol": "nucleus_sample10",
            "generation_seed": generation_seed,
            "policy_adapter_sha256": f"{name}-checkpoint",
            "policy_training_run_sha256": f"{name}-run",
            "policy_manifest_sha256": f"{name}-manifest",
            "experimental_training_signature_sha256": f"{name}-signature",
        }
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        seeded_paths.append(path)
    try:
        paired_differences(
            {1958: seeded_paths[0]},
            {1958: seeded_paths[1]},
            ["strict_catalog_violation_top1"],
        )
    except ValueError as error:
        assert "generation_seed" in str(error)
    else:
        raise AssertionError("Sample runs with different generation seeds were paired")

    k_paths = []
    for name, training_k in (("baseline_k3", "3"), ("method_k19", "19")):
        path = tmp_path / f"{name}.csv"
        row = {
            **common,
            "protocol": "free_greedy",
            "training_neg_num": training_k,
            "policy_adapter_sha256": f"{name}-checkpoint",
            "policy_training_run_sha256": f"{name}-run",
            "policy_manifest_sha256": f"{name}-manifest",
            "experimental_training_signature_sha256": f"{name}-signature",
        }
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        k_paths.append(path)
    try:
        paired_differences(
            {1958: k_paths[0]},
            {1958: k_paths[1]},
            ["strict_catalog_violation_top1"],
        )
    except ValueError as error:
        assert "different training K" in str(error)
    else:
        raise AssertionError("A K=3 versus K=19 mechanism comparison was accepted")
    diagnostic = paired_differences(
        {1958: k_paths[0]},
        {1958: k_paths[1]},
        ["strict_catalog_violation_top1"],
        allow_training_k_mismatch=True,
    )
    assert diagnostic[1958]["provenance"]["training_k_comparison"] == (
        "cross_k_diagnostic_explicitly_allowed"
    )
    try:
        paired_differences(
            {1958: k_paths[0]},
            {1958: k_paths[0]},
            ["strict_catalog_violation_top1"],
        )
    except ValueError as error:
        assert "same per-example file" in str(error)
    else:
        raise AssertionError("A result was compared with itself")


def test_crossed_bootstrap_uses_one_shared_user_resample_across_seeds():
    # Both seeds have identical user-level deltas [0, 2]. A shared resample can
    # only produce 0, 1, or 2. Independent within-seed resampling would also
    # manufacture 0.5 and 1.5, revealing that the crossed pairing was broken.
    differences = {
        1958: {"clusters": ["u1", "u2"], "metrics": {"m": [0.0, 2.0]}},
        2027: {"clusters": ["u1", "u2"], "metrics": {"m": [0.0, 2.0]}},
    }
    draws = hierarchical_bootstrap_all(
        differences, ["m"], samples=500, seed=7
    )[:, 0]
    assert set(np.unique(draws)).issubset({0.0, 1.0, 2.0})


def test_paired_compare_rejects_checkpoint_reused_across_training_seeds(
    tmp_path: Path,
):
    baseline, method = {}, {}
    for seed in (1958, 2027):
        common = {
            "id": "x",
            "user_id": "u",
            "result_family": "candidate_ranking",
            "protocol": "candidate_ranking",
            "dataset": "movielens",
            "split": "test",
            "catalog_scope": "observed_union",
            "catalog_sha256": "catalog-hash",
            "generation_catalog_sha256": "catalog-hash",
            "split_sha256": "split-hash",
            "evaluation_seed": str(seed),
            "generation_seed": str(seed),
            "training_seed": str(seed),
            "experimental_training_signature_sha256": "shared-signature",
            "binding_strength": "training_time_atomic",
            "training_family": "preference",
            "training_neg_num": "3",
            "sft_initialization_adapter_sha256": f"sft-init-{seed}",
            "sft_initialization_training_seed": str(seed),
            "training_artifact_content_sha256": "artifact-content",
            "training_control_signature_sha256": "preference-controls",
            "policy_training_run_sha256": f"run-{seed}",
            "policy_manifest_sha256": f"manifest-{seed}",
            "base_model_identity_sha256": "base-model",
            "model_name": "Mistral-7B",
            "decoding_signature": "fixed",
            "evaluated_ids_sha256": "evaluated-ids",
            "n_full_split_examples": "1",
            "n_evaluated_examples": "1",
            "formal_evaluation_eligible": "True",
            "overall_accuracy": "1",
        }
        for arm, checkpoint, target in (
            ("baseline", "same-checkpoint", baseline),
            ("method", f"method-checkpoint-{seed}", method),
        ):
            path = tmp_path / f"{arm}_{seed}.csv"
            row = {**common, "policy_adapter_sha256": checkpoint}
            row["experimental_training_signature_sha256"] = f"{arm}-signature"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            target[seed] = path
    try:
        paired_differences(baseline, method, ["overall_accuracy"])
    except ValueError as error:
        assert "pseudoreplication" in str(error)
    else:
        raise AssertionError("One checkpoint was accepted as two training seeds")


def test_paired_compare_rejects_training_signature_drift_across_seeds(
    tmp_path: Path,
):
    baseline, method = {}, {}
    for seed in (1958, 2027):
        common = {
            "id": "x",
            "user_id": "u",
            "result_family": "candidate_ranking",
            "protocol": "candidate_ranking",
            "dataset": "movielens",
            "split": "test",
            "catalog_scope": "observed_union",
            "catalog_sha256": "catalog-hash",
            "generation_catalog_sha256": "catalog-hash",
            "split_sha256": "split-hash",
            "evaluation_seed": str(seed),
            "generation_seed": "not_applicable",
            "training_seed": str(seed),
            "binding_strength": "training_time_atomic",
            "training_family": "preference",
            "training_neg_num": "3",
            "sft_initialization_adapter_sha256": f"sft-init-{seed}",
            "sft_initialization_training_seed": str(seed),
            "training_artifact_content_sha256": "artifact-content",
            "training_control_signature_sha256": "preference-controls",
            "base_model_identity_sha256": "base-model",
            "model_name": "Mistral-7B",
            "decoding_signature": "fixed",
            "evaluated_ids_sha256": "evaluated-ids",
            "n_full_split_examples": "1",
            "n_evaluated_examples": "1",
            "formal_evaluation_eligible": "True",
            "overall_accuracy": "1",
        }
        for arm, signature, target in (
            ("baseline", "baseline-fixed", baseline),
            (
                "method",
                "method-seed-variant" if seed == 2027 else "method-fixed",
                method,
            ),
        ):
            path = tmp_path / f"signature_{arm}_{seed}.csv"
            row = {
                **common,
                "experimental_training_signature_sha256": signature,
                "policy_adapter_sha256": f"{arm}-checkpoint-{seed}",
                "policy_training_run_sha256": f"{arm}-run-{seed}",
                "policy_manifest_sha256": f"{arm}-manifest-{seed}",
            }
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            target[seed] = path
    try:
        paired_differences(baseline, method, ["overall_accuracy"])
    except ValueError as error:
        assert "method_experimental_training_signature" in str(error)
    else:
        raise AssertionError("Different method hyperparameters were mixed across seeds")
