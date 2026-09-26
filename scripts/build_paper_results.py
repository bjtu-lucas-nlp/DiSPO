#!/usr/bin/env python3
"""Build protocol-separated paper tables and diagnostic figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dehallucination_sdpo.data import v2_method_family


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


RANKING_METRICS = [
    "overall_accuracy",
    "hr_at_1",
    "hr_at_3",
    "hr_at_5",
    "hr_at_10",
    "ndcg_at_1",
    "ndcg_at_3",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
]
GREEDY_METRICS = [
    "strict_correct_top1",
    "strict_wrong_in_slate_top1",
    "strict_in_catalog_outside_slate_top1",
    "strict_slate_violation_top1",
    "canonical_slate_violation_top1",
    "strict_catalog_violation_top1",
    "canonical_catalog_violation_top1",
    "complete_item_token_rate",
    "trajectory_support_loss_top1",
    "trajectory_support_loss_per_prefix_top1",
    "support_mass_mean_micro",
    "support_hazard_mean_micro",
    "support_hazard_max_top1",
    "trie_exit_rate",
]
GREEDY_OPTIONAL_METRICS = [
    "entity_catalog_ood_top1",
    "fabricated_item_top1",
    "format_invalid_top1",
]
STRESS_METRICS = [
    "strict_slate_violation_rate",
    "any_strict_slate_violation",
    "canonical_slate_violation_rate",
    "any_canonical_slate_violation",
    "strict_catalog_violation_rate",
    "any_strict_catalog_violation",
    "canonical_catalog_violation_rate",
    "any_canonical_catalog_violation",
    "strict_unique_output_fraction",
    "canonical_unique_output_fraction",
    "trajectory_support_loss_mean",
    "support_mass_mean_micro",
    "support_hazard_mean_micro",
]
STRESS_OPTIONAL_METRICS = [
    "entity_catalog_ood_rate",
    "any_entity_catalog_ood",
    "fabricated_item_rate",
    "any_fabricated_item",
]

KNOWN_PAPER_OUTPUTS = [
    "run_level_metrics.csv",
    "table_ranking.csv",
    "table_ranking.tex",
    "table_hallucination_greedy.csv",
    "table_hallucination_greedy.tex",
    "table_sampling_stress.csv",
    "table_sampling_stress.tex",
    "table_beam_diagnostic.csv",
    "joined_ranking_greedy_runs.csv",
    "missing_ranking_greedy_pairs.json",
    "fig_pareto.pdf",
    "fig_pareto.png",
    "fig_k_robustness.pdf",
    "fig_k_robustness.png",
    "fig_first_exit_cdf.pdf",
    "fig_first_exit_cdf.png",
    "fig_training_dynamics.pdf",
    "fig_training_dynamics.png",
]


def read_registry(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "result_family",
        "protocol",
        "model",
        "dataset",
        "method",
        "seed",
        "train_neg_num",
        "lambda_support",
        "split",
        "catalog_scope",
        "catalog_sha256",
        "metrics_json",
    }
    missing = required - set(rows[0] if rows else [])
    if missing:
        raise ValueError(f"Registry is empty or missing columns: {sorted(missing)}")
    for line, row in enumerate(rows, 2):
        empty = sorted(
            key
            for key in required - {"lambda_support"}
            if not str(row.get(key, "")).strip()
        )
        if empty:
            raise ValueError(f"Registry line {line} has empty required fields: {empty}")
    return rows


def is_selected(row: Mapping[str, Any]) -> bool:
    return str(row.get("selected", "1")).strip().lower() not in {"0", "false", "no"}


def normalized_k(value: Any) -> str:
    raw = str(value).strip().lower()
    if raw in {"", "n/a", "na", "none", "null", "-"}:
        return "n/a"
    parsed = int(raw)
    if parsed < 1:
        raise ValueError(f"train_neg_num must be positive or n/a; got {value!r}")
    return str(parsed)


def _normalized_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")


def _registry_lambda(value: Any) -> float:
    raw = str(value).strip().casefold()
    if raw in {"", "n/a", "na", "none", "null", "-"}:
        return 0.0
    parsed = float(raw)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"lambda_support must be finite and non-negative: {value!r}")
    return parsed


def _training_method(training_config: Mapping[str, Any]) -> str:
    if "neg_num" not in training_config:
        return (
            "continued_sft"
            if str(training_config.get("resume_adapter", "")).strip()
            else "sft"
        )
    if int(training_config.get("objective_schema_version", 1)) == 2:
        expected = v2_method_family(training_config)
        recorded = str(training_config.get("method_family", ""))
        if recorded != expected:
            raise ValueError(
                f"V2 method_family is inconsistent: {recorded!r} != {expected!r}"
            )
        return expected
    active = []
    if float(training_config.get("lambda_nll", 0.0) or 0.0) > 0:
        active.append("chosen_nll")
    if float(training_config.get("lambda_floor", 0.0) or 0.0) > 0:
        active.append("ref_floor")
    support = float(training_config.get("lambda_support", 0.0) or 0.0)
    if support > 0:
        source = str(training_config.get("support_source", ""))
        if source == "chosen_static":
            active.append("static_support")
        elif source == "on_policy":
            active.append(
                "dehall_first_exit"
                if str(training_config.get("support_prefix_mode", "")) == "first_exit"
                else "dehall_sdpo"
            )
        else:
            raise ValueError("Positive lambda_support has an invalid support_source")
    if len(active) > 1:
        raise ValueError(
            f"Combined training objective needs an explicit registered family: {active}"
        )
    if active:
        return active[0]
    return "dpo" if int(training_config["neg_num"]) == 1 else "sdpo"


def _method_label_matches(recorded: Any, expected: str) -> bool:
    label = _normalized_label(recorded)
    compact = label.replace("_", "")
    expected_compact = expected.replace("_", "")
    aliases = {
        "sdpo": ("sdpo", "softmaxdpo"),
        "dehall_sdpo": ("dehallsdpo", "dehallucinationsdpo"),
        "dehall_first_exit": (
            "dehallfirstexit",
            "dehallucinationfirstexit",
        ),
    }.get(expected, (expected_compact,))
    return any(compact == alias or compact.startswith(alias) for alias in aliases)


def _model_label_matches(recorded: Any, resolved_identifier: str) -> bool:
    label = re.sub(r"[^a-z0-9]+", "", str(recorded).casefold())
    identifier = re.sub(r"[^a-z0-9]+", "", resolved_identifier.casefold())
    return bool(label) and (label in identifier or identifier in label)


def metric_means(path: str) -> Tuple[Dict[str, float], Dict[str, Any]]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    means = {key: float(value["mean"]) for key, value in payload["metrics"].items()}
    if not all(math.isfinite(value) for value in means.values()):
        raise ValueError(f"Metrics contain NaN or infinity: {path}")
    return means, payload


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value: Any) -> str:
    return str(value).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def latex_value(row: Mapping[str, Any], metric: str) -> str:
    mean_key, sd_key = f"{metric}_mean", f"{metric}_sd"
    if mean_key not in row:
        return "--"
    value = float(row[mean_key])
    raw_sd = row.get(sd_key, "")
    return f"{value:.3f}" if raw_sd in {"", None} else f"{value:.3f} $\\pm$ {float(raw_sd):.3f}"


def write_latex_table(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[Tuple[str, str]],
) -> None:
    if not rows:
        return
    alignment = "llllllll" + "r" * len(columns)
    lines = [
        f"\\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        "Model & Dataset & Split & Catalog & Method & $K$ & $\\lambda$ & Protocol & "
        + " & ".join(label for _, label in columns)
        + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [
            latex_escape(row["model"]),
            latex_escape(row["dataset"]),
            latex_escape(row["split"]),
            latex_escape(row["catalog_scope"]),
            latex_escape(row["method"]),
            latex_escape(row["train_neg_num"]),
            latex_escape(row.get("lambda_support", "")),
            latex_escape(row["protocol"]),
        ] + [latex_value(row, metric) for metric, _ in columns]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_runs(registry: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    runs = []
    seen_metric_paths = set()
    for raw in registry:
        if not is_selected(raw):
            continue
        row: Dict[str, Any] = dict(raw)
        metrics_path = Path(raw["metrics_json"]).expanduser().resolve()
        if metrics_path in seen_metric_paths:
            raise ValueError(
                f"The same metrics.json is registered more than once: {metrics_path}"
            )
        seen_metric_paths.add(metrics_path)
        means, payload = metric_means(str(metrics_path))
        if int(payload.get("metric_schema_version", 0) or 0) != 3:
            raise ValueError(
                f"Paper aggregation requires metric_schema_version=3: {raw['metrics_json']}"
            )
        row.update(means)
        row["seed"] = int(raw["seed"])
        if payload.get("training_seed") is None or int(
            payload["training_seed"]
        ) != row["seed"]:
            raise ValueError(
                f"Registry/true training seed mismatch: {raw['metrics_json']}"
            )
        row["training_seed"] = int(payload["training_seed"])
        if payload.get("evaluation_seed") is None or payload.get("generation_seed") is None:
            raise ValueError(
                f"Result is missing evaluation/generation seed: {raw['metrics_json']}"
            )
        row["evaluation_seed"] = payload["evaluation_seed"]
        row["generation_seed"] = payload["generation_seed"]
        if payload.get("formal_evaluation_eligible") is not True:
            raise ValueError(
                f"Paper aggregation rejects smoke/subset evaluation: {raw['metrics_json']}"
            )
        n_full = int(payload.get("n_full_split_examples", -1))
        n_evaluated = int(payload.get("n_evaluated_examples", -1))
        if n_full <= 0 or n_evaluated != n_full or int(
            payload.get("n_examples", -1)
        ) != n_evaluated:
            raise ValueError(
                f"Paper aggregation requires the complete frozen split: {raw['metrics_json']}"
            )
        evaluated_ids_sha256 = str(payload.get("evaluated_ids_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", evaluated_ids_sha256):
            raise ValueError(
                f"Result lacks a valid evaluated-ID SHA-256: {raw['metrics_json']}"
            )
        row["n_full_split_examples"] = n_full
        row["n_evaluated_examples"] = n_evaluated
        row["evaluated_ids_sha256"] = evaluated_ids_sha256
        per_example_path = metrics_path.parent / "per_example.csv"
        expected_per_example_hash = str(
            payload.get("output_integrity", {}).get("per_example_csv_sha256") or ""
        )
        if (
            not per_example_path.is_file()
            or not expected_per_example_hash
            or sha256_file(per_example_path) != expected_per_example_hash
        ):
            raise ValueError(
                f"Paper aggregation requires the hash-bound per_example.csv: {metrics_path}"
            )
        with per_example_path.open(newline="", encoding="utf-8") as handle:
            evaluated_rows = list(csv.DictReader(handle))
        evaluated_ids = [str(item.get("id", "")).strip() for item in evaluated_rows]
        if (
            len(evaluated_ids) != n_evaluated
            or any(not value for value in evaluated_ids)
            or len(set(evaluated_ids)) != len(evaluated_ids)
            or sha256_json(evaluated_ids) != evaluated_ids_sha256
        ):
            raise ValueError(
                f"per_example.csv IDs/count disagree with formal result provenance: {metrics_path}"
            )
        registered_per_example = str(raw.get("per_example_csv", "")).strip()
        if registered_per_example and Path(registered_per_example).expanduser().resolve() != (
            per_example_path
        ):
            raise ValueError(
                f"Registry per_example_csv is not the metrics-bound file: {metrics_path}"
            )
        policy_adapter_sha256 = str(payload.get("policy_adapter_sha256") or "")
        training_run = payload.get("policy_training_run_provenance")
        adapter_provenance = payload.get("policy_adapter_provenance")
        if (
            not policy_adapter_sha256
            or not isinstance(adapter_provenance, dict)
            or str(adapter_provenance.get("content_sha256") or "")
            != policy_adapter_sha256
        ):
            raise ValueError(
                "Paper aggregation requires a verified policy adapter content hash: "
                f"{raw['metrics_json']}"
            )
        if (
            not isinstance(training_run, dict)
            or training_run.get("found") is not True
            or int(training_run.get("training_seed", -1)) != row["seed"]
            or not training_run.get("sha256")
            or training_run.get("checkpoint_binding_verified") is not True
            or not training_run.get("policy_manifest_sha256")
        ):
            raise ValueError(
                "Paper aggregation requires a manifest-bound training run_config and true "
                f"training seed: {raw['metrics_json']}"
            )
        row["policy_adapter_sha256"] = policy_adapter_sha256
        row["policy_training_run_sha256"] = str(training_run["sha256"])
        row["policy_manifest_sha256"] = str(training_run["policy_manifest_sha256"])
        training_config = training_run.get("training_config")
        if not isinstance(training_config, dict):
            raise ValueError(f"Training objective provenance is missing: {raw['metrics_json']}")
        experiment_config = training_run.get("experimental_training_config")
        experiment_signature = str(
            training_run.get("experimental_training_signature_sha256") or ""
        )
        missing_training_fields = training_run.get(
            "missing_required_training_config_fields"
        )
        if (
            not isinstance(experiment_config, dict)
            or not re.fullmatch(r"[0-9a-f]{64}", experiment_signature)
            or missing_training_fields not in ([], ())
        ):
            raise ValueError(
                "Formal aggregation requires a complete seed-invariant training "
                f"signature: {raw['metrics_json']}"
            )
        if str(payload.get("experimental_training_signature_sha256") or "") != (
            experiment_signature
        ):
            raise ValueError(
                f"Result/training-manifest signature mismatch: {raw['metrics_json']}"
            )
        binding_strength = str(training_run.get("binding_strength") or "")
        if binding_strength not in {
            "training_time_atomic",
            "posthoc_existing_run_config",
            "user_attested_posthoc",
        } or str(payload.get("binding_strength") or "") != binding_strength:
            raise ValueError(
                f"Result lacks a disclosed checkpoint binding strength: {raw['metrics_json']}"
            )
        row["experimental_training_signature_sha256"] = experiment_signature
        row["binding_strength"] = binding_strength
        training_identity = {
            "training_family": training_run.get("training_family"),
            "sft_initialization_adapter_sha256": training_run.get(
                "sft_initialization_adapter_sha256"
            ),
            "sft_initialization_training_seed": training_run.get(
                "sft_initialization_training_seed"
            ),
            "training_artifact_content_sha256": training_run.get(
                "training_artifact_content_sha256"
            ),
            "training_control_signature_sha256": training_run.get(
                "training_control_signature_sha256"
            ),
        }
        if training_identity["training_family"] not in {
            "sft",
            "continued_sft",
            "preference",
        }:
            raise ValueError(f"Invalid training family: {raw['metrics_json']}")
        for field in (
            "sft_initialization_adapter_sha256",
            "training_artifact_content_sha256",
            "training_control_signature_sha256",
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", str(training_identity[field] or "")):
                raise ValueError(
                    f"Missing/invalid {field} in policy manifest: {raw['metrics_json']}"
                )
        if isinstance(training_identity["sft_initialization_training_seed"], bool):
            raise ValueError(f"Invalid SFT initialization seed: {raw['metrics_json']}")
        try:
            training_identity["sft_initialization_training_seed"] = int(
                training_identity["sft_initialization_training_seed"]
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid SFT initialization seed: {raw['metrics_json']}"
            ) from error
        for field, value in training_identity.items():
            if payload.get(field) != value:
                raise ValueError(
                    f"Result/policy-manifest {field} mismatch: {raw['metrics_json']}"
                )
            row[field] = value
        row["train_neg_num"] = normalized_k(raw["train_neg_num"])
        expected_k = normalized_k(training_config.get("neg_num", "n/a"))
        if row["train_neg_num"] != expected_k:
            raise ValueError(
                "Registry train_neg_num disagrees with the bound run_config: "
                f"registry={row['train_neg_num']}, training={expected_k}"
            )
        registry_lambda = _registry_lambda(raw.get("lambda_support", ""))
        training_lambda = float(training_config.get("lambda_support", 0.0) or 0.0)
        if not math.isclose(registry_lambda, training_lambda, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "Registry lambda_support disagrees with the bound run_config: "
                f"registry={registry_lambda}, training={training_lambda}"
            )
        expected_method = _training_method(training_config)
        if not _method_label_matches(raw["method"], expected_method):
            raise ValueError(
                "Registry method disagrees with the bound training objective: "
                f"registry={raw['method']!r}, training={expected_method!r}"
            )
        row["training_method"] = expected_method
        row["training_signature"] = json.dumps(
            experiment_config, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        evaluated_model_location_or_identifier = str(
            payload.get("model_name_resolved_or_identifier") or ""
        )
        if not evaluated_model_location_or_identifier or not str(raw["model"]).strip():
            raise ValueError(
                "Registry model label and evaluated model location/identifier must "
                f"both be non-empty: {raw['metrics_json']}"
            )
        relocation = training_run.get("legacy_relocation_provenance")
        archived_model_name = ""
        if isinstance(relocation, dict):
            model_change = (relocation.get("relocated_fields") or {}).get(
                "model_name"
            )
            if isinstance(model_change, dict):
                archived_model_name = str(
                    model_change.get("archived_value") or ""
                )
        policy_adapter = payload.get("policy_adapter_provenance")
        adapter_declared_model = (
            str(policy_adapter.get("base_model_name_or_path") or "")
            if isinstance(policy_adapter, dict)
            else ""
        )
        model_descriptors = [
            str(training_config.get("model_name") or ""),
            adapter_declared_model,
            archived_model_name,
        ]
        if not any(
            descriptor and _model_label_matches(raw["model"], descriptor)
            for descriptor in model_descriptors
        ):
            raise ValueError(
                "Registry model label disagrees with the manifest-bound training "
                f"model descriptors: registry={raw['model']!r}, "
                f"descriptors={model_descriptors!r}"
            )
        # The content hash below is the machine-independent identity.  Keep a
        # human label for grouping so copied runs do not split by absolute path.
        row["model_identifier"] = str(raw["model"])
        row["evaluated_model_location_or_identifier"] = (
            evaluated_model_location_or_identifier
        )
        base_model = payload.get("base_model_provenance")
        bound_base_model = training_run.get("base_model_provenance")
        if (
            not isinstance(base_model, dict)
            or not isinstance(bound_base_model, dict)
            or not base_model.get("identity_sha256")
            or base_model.get("weight_content_hashed") is not True
            or bound_base_model.get("weight_content_hashed") is not True
            or base_model.get("identity_sha256")
            != bound_base_model.get("identity_sha256")
        ):
            raise ValueError(
                f"Evaluated base model is not the manifest-bound base model: {raw['metrics_json']}"
            )
        row["base_model_identity_sha256"] = str(base_model["identity_sha256"])
        split_sha256 = str(payload.get("split_sha256") or "")
        if not split_sha256:
            raise ValueError(f"Result is missing split_sha256: {raw['metrics_json']}")
        row["split_sha256"] = split_sha256
        expected_family = str(payload.get("result_family", ""))
        expected_protocol = str(payload.get("protocol", ""))
        if expected_family and expected_family != row["result_family"]:
            raise ValueError(f"Registry/result family mismatch: {raw['metrics_json']}")
        if expected_protocol and expected_protocol != row["protocol"]:
            raise ValueError(f"Registry/result protocol mismatch: {raw['metrics_json']}")
        if row["result_family"] == "candidate_ranking" and row["protocol"] != "candidate_ranking":
            raise ValueError("Candidate-ranking rows must use protocol=candidate_ranking")
        if row["result_family"] == "free_generation" and row["protocol"] == "candidate_ranking":
            raise ValueError("Generation rows cannot use candidate_ranking protocol")
        for registry_key, payload_key in (
            ("dataset", "dataset"),
            ("split", "split"),
            ("catalog_scope", "catalog_scope"),
            ("catalog_sha256", "catalog_sha256"),
        ):
            payload_value = payload.get(payload_key)
            if payload_value is not None and str(payload_value) != str(row[registry_key]):
                raise ValueError(
                    f"Registry/result {registry_key} mismatch: {raw['metrics_json']}"
                )
        generation_catalog_hash = str(
            payload.get("generation_catalog_sha256")
            or payload.get("catalog_sha256")
            or ""
        )
        split_hash = str(payload.get("split_sha256") or "")
        if not generation_catalog_hash:
            raise ValueError(
                f"Result is missing generation_catalog_sha256: {raw['metrics_json']}"
            )
        row["generation_catalog_sha256"] = generation_catalog_hash
        if row["result_family"] == "free_generation":
            compatibility = payload.get("policy_training_compatibility")
            if not isinstance(compatibility, dict) or not all(
                compatibility.get(key) is True
                for key in (
                    "artifact_content_identity_verified",
                    "artifact_manifest_hash_verified",
                    "artifact_content_hashes_verified",
                    "all_training_artifact_content_hashes_verified",
                    "base_model_identity_verified",
                    "base_model_weight_content_verified",
                    "adapter_base_model_binding_verified",
                    "prompt_token_budget_verified",
                )
            ):
                raise ValueError(
                    "Generation policy/model/artifact provenance is not fully verified: "
                    f"{raw['metrics_json']}"
                )
            decoding_parameters = payload.get("decoding_parameters")
            bound_prompt_length = training_config.get("max_prompt_length")
            if (
                not isinstance(decoding_parameters, dict)
                or bound_prompt_length is None
                or int(decoding_parameters.get("max_prompt_length", -1))
                != int(bound_prompt_length)
            ):
                raise ValueError(
                    "Generation max_prompt_length differs from the manifest-bound "
                    f"training budget: {raw['metrics_json']}"
                )
            status_path = metrics_path.parent / "evaluation_status.json"
            if not status_path.is_file():
                raise FileNotFoundError(
                    f"Missing generation evaluation completion record: {status_path}"
                )
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if (
                status.get("completed") is not True
                or status.get("metrics_json_sha256") != sha256_file(metrics_path)
            ):
                raise ValueError(
                    f"Generation evaluation is incomplete or metrics hash changed: {metrics_path}"
                )
            integrity = payload.get("input_integrity", {})
            if integrity.get("prediction_hash_verified") is not True:
                raise ValueError(
                    "Paper aggregation requires schema-v3 generation with a verified "
                    f"prediction hash: {raw['metrics_json']}"
                )
            if integrity.get(
                "all_training_artifact_content_hashes_stable"
            ) is not True:
                raise ValueError(
                    "Paper aggregation requires train/validation/test/catalog to "
                    f"remain stable throughout generation evaluation: {raw['metrics_json']}"
                )
            decoding = payload.get("decoding_parameters")
            if not isinstance(decoding, dict):
                raise ValueError(
                    "Schema-v3 generation metrics must record decoding_parameters: "
                    f"{raw['metrics_json']}"
                )
            required_decoding = {
                "decode_mode",
                "num_beams",
                "num_return_sequences",
                "temperature",
                "top_p",
                "max_new_tokens",
                "max_prompt_length",
                "load_in_4bit",
                "diagnostic_micro_batch_size",
            }
            missing_decoding = sorted(required_decoding - set(decoding))
            if missing_decoding:
                raise ValueError(
                    f"Generation decoding parameters are incomplete {missing_decoding}: "
                    f"{raw['metrics_json']}"
                )
            library_versions = payload.get("generation_library_versions")
            if not isinstance(library_versions, dict) or not {
                "transformers", "torch"
            }.issubset(library_versions):
                raise ValueError(
                    "Schema-v3 generation metrics must record transformers/torch "
                    f"versions: {raw['metrics_json']}"
                )
            row["decoding_signature"] = json.dumps(
                {
                    "decoding_parameters": {
                        key: decoding[key] for key in sorted(required_decoding)
                    },
                    "generation_library_versions": library_versions,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            adjudication = payload.get("adjudication", {})
            if (
                int(adjudication.get("n_canonical_unmatched_occurrences", 0) or 0) > 0
                and any(
                    name in means
                    for name in (
                        "entity_catalog_ood_top1",
                        "entity_catalog_ood_rate",
                        "fabricated_item_top1",
                        "fabricated_item_rate",
                    )
                )
                and not adjudication.get("input_sha256")
            ):
                raise ValueError(
                    "Resolved Entity-OOD/fabrication metrics with unmatched outputs "
                    f"require a hashed adjudication file: {metrics_path}"
                )
        else:
            compatibility = payload.get("policy_training_compatibility")
            if not isinstance(compatibility, dict) or not all(
                compatibility.get(key) is True
                for key in (
                    "training_run_config_found",
                    "token_budgets_verified",
                    "artifact_content_identity_verified",
                    "artifact_manifest_hash_verified",
                    "artifact_content_hashes_verified",
                    "all_training_artifact_content_hashes_verified",
                    "base_model_identity_verified",
                    "base_model_weight_content_verified",
                    "adapter_base_model_binding_verified",
                )
            ):
                raise ValueError(
                    "Ranking policy/model/artifact provenance is not fully verified: "
                    f"{raw['metrics_json']}"
                )
            ranking_integrity = payload.get("input_integrity", {})
            if ranking_integrity.get(
                "all_training_artifact_content_hashes_stable"
            ) is not True:
                raise ValueError(
                    "Paper aggregation requires train/validation/test/catalog to "
                    f"remain stable throughout candidate scoring: {raw['metrics_json']}"
                )
            if str(payload.get("policy_run_config_sha256") or "") != row[
                "policy_training_run_sha256"
            ]:
                raise ValueError(
                    f"Ranking run_config hashes disagree: {raw['metrics_json']}"
                )
            config_path = metrics_path.parent / "ranking_config.json"
            if not config_path.is_file():
                raise FileNotFoundError(
                    f"Missing ranking completion record: {config_path}"
                )
            ranking_config = json.loads(config_path.read_text(encoding="utf-8"))
            if (
                ranking_config.get("completed") is not True
                or ranking_config.get("metrics_json_sha256") != sha256_file(metrics_path)
            ):
                raise ValueError(
                    f"Ranking evaluation is incomplete or metrics hash changed: {metrics_path}"
                )
            scoring_parameters = payload.get("scoring_parameters")
            if not isinstance(scoring_parameters, dict):
                raise ValueError(
                    "Schema-v3 ranking metrics must record scoring_parameters: "
                    f"{raw['metrics_json']}"
                )
            row["decoding_signature"] = json.dumps(
                scoring_parameters,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        runs.append(row)
    checkpoint_identities: Dict[str, Tuple[Any, ...]] = {}
    for row in runs:
        checkpoint = str(row["policy_adapter_sha256"])
        identity = (
            int(row["training_seed"]),
            str(row["policy_training_run_sha256"]),
            str(row["policy_manifest_sha256"]),
            str(row["model_identifier"]),
            str(row["base_model_identity_sha256"]),
            str(row["training_method"]),
            str(row["train_neg_num"]),
            _registry_lambda(row.get("lambda_support", "")),
            str(row["training_signature"]),
            str(row["experimental_training_signature_sha256"]),
            str(row["binding_strength"]),
            str(row["training_family"]),
            str(row["sft_initialization_adapter_sha256"]),
            str(row["sft_initialization_training_seed"]),
            str(row["training_artifact_content_sha256"]),
            str(row["training_control_signature_sha256"]),
        )
        previous = checkpoint_identities.get(checkpoint)
        if previous is not None and previous != identity:
            raise ValueError(
                "One policy adapter checkpoint is registered under conflicting "
                f"training identities (pseudoreplication/mislabeling): {checkpoint}"
            )
        checkpoint_identities[checkpoint] = identity
    fairness_by_seed: Dict[Tuple[str, ...], Dict[str, set[str]]] = defaultdict(
        lambda: {
            "sft_initialization": set(),
            "artifact": set(),
            "preference_controls": set(),
        }
    )
    for row in runs:
        key = (
            str(row["model_identifier"]),
            str(row["base_model_identity_sha256"]),
            str(row["dataset"]),
            str(row["split"]),
            str(row["split_sha256"]),
            str(row["seed"]),
        )
        fairness_by_seed[key]["sft_initialization"].add(
            str(row["sft_initialization_adapter_sha256"])
        )
        fairness_by_seed[key]["artifact"].add(
            str(row["training_artifact_content_sha256"])
        )
        if row["training_family"] == "preference":
            fairness_by_seed[key]["preference_controls"].add(
                str(row["training_control_signature_sha256"])
            )
    for key, identities in fairness_by_seed.items():
        if len(identities["sft_initialization"]) != 1:
            raise ValueError(
                f"Methods at the same training seed use different SFT initializations: {key}"
            )
        if len(identities["artifact"]) != 1:
            raise ValueError(
                f"Methods at the same training seed use different frozen artifacts: {key}"
            )
        if len(identities["preference_controls"]) > 1:
            raise ValueError(
                f"Preference methods differ in non-objective controls: {key}"
            )
    return runs


def group_key(row: Mapping[str, Any]) -> Tuple[str, ...]:
    return (
        str(row.get("model", "")),
        str(row["model_identifier"]),
        str(row["base_model_identity_sha256"]),
        str(row["dataset"]),
        str(row["split"]),
        str(row["split_sha256"]),
        str(row["evaluated_ids_sha256"]),
        str(row["n_full_split_examples"]),
        str(row["method"]),
        str(row["train_neg_num"]),
        str(row.get("lambda_support", "")),
        str(row["catalog_scope"]),
        str(row["catalog_sha256"]),
        str(row["generation_catalog_sha256"]),
        str(row["training_artifact_content_sha256"]),
        str(row["result_family"]),
        str(row["protocol"]),
        str(row.get("decoding_signature", "n/a")),
    )


def aggregate(
    runs: Sequence[Dict[str, Any]],
    family: str,
    protocols: Sequence[str],
    metric_names: Sequence[str],
    optional_metric_names: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    declared_identities: Dict[Tuple[str, ...], Tuple[str, ...]] = {}
    for row in runs:
        if not is_selected(row) or row["result_family"] != family:
            continue
        if row["protocol"] not in protocols:
            continue
        declared_key = (
            str(row.get("model", "")),
            str(row["model_identifier"]),
            str(row["dataset"]),
            str(row["split"]),
            str(row["split_sha256"]),
            str(row["method"]),
            str(row["train_neg_num"]),
            str(row.get("lambda_support", "")),
            str(row["catalog_scope"]),
            str(row["catalog_sha256"]),
            str(row["generation_catalog_sha256"]),
            str(row["result_family"]),
            str(row["protocol"]),
            str(row.get("decoding_signature", "n/a")),
        )
        identity = (
            str(row["base_model_identity_sha256"]),
            str(row["evaluated_ids_sha256"]),
            str(row["n_full_split_examples"]),
            str(row["experimental_training_signature_sha256"]),
            str(row["binding_strength"]),
            str(row["training_family"]),
            str(row["training_artifact_content_sha256"]),
            str(row["training_control_signature_sha256"]),
        )
        previous_identity = declared_identities.get(declared_key)
        if previous_identity is not None and previous_identity != identity:
            raise ValueError(
                "Declared training-seed group mixes base weights, evaluated IDs, "
                "training configuration, or binding strength: "
                f"key={declared_key}, identities={previous_identity, identity}"
            )
        declared_identities[declared_key] = identity
        grouped[group_key(row)].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        seeds = [row["seed"] for row in group]
        if len(seeds) != len(set(seeds)):
            raise ValueError(
                "Duplicate seed within an identical method/protocol group: "
                f"key={key}, seeds={seeds}"
            )
        adapter_hashes = [str(row["policy_adapter_sha256"]) for row in group]
        if len(adapter_hashes) != len(set(adapter_hashes)):
            raise ValueError(
                "Distinct training seeds reuse the same policy adapter checkpoint "
                f"(pseudoreplication): key={key}, seeds={seeds}"
            )
        experiment_signatures = {
            str(row["experimental_training_signature_sha256"]) for row in group
        }
        if len(experiment_signatures) != 1:
            raise ValueError(
                "Training seeds mix different objective/optimizer/LoRA/sampling "
                f"configurations: key={key}, signatures={sorted(experiment_signatures)}"
            )
        binding_strengths = {str(row["binding_strength"]) for row in group}
        if len(binding_strengths) != 1:
            raise ValueError(
                f"Training seeds mix checkpoint binding strengths: {sorted(binding_strengths)}"
            )
        training_families = {str(row["training_family"]) for row in group}
        artifact_identities = {
            str(row["training_artifact_content_sha256"]) for row in group
        }
        control_signatures = {
            str(row["training_control_signature_sha256"]) for row in group
        }
        if len(training_families) != 1 or len(artifact_identities) != 1 or len(
            control_signatures
        ) != 1:
            raise ValueError(
                "Training seeds mix family, frozen data, or non-objective controls: "
                f"key={key}"
            )
        initialization_hashes = {
            str(row["sft_initialization_adapter_sha256"]) for row in group
        }
        if len(initialization_hashes) == 1:
            initialization_design = (
                "fixed_shared_sft_initialization_across_policy_seeds"
            )
        elif all(
            int(row["sft_initialization_training_seed"]) == int(row["seed"])
            for row in group
        ):
            initialization_design = "seed_matched_sft_initialization"
        else:
            raise ValueError(
                "Training-seed group mixes non-matched SFT initializations: "
                f"key={key}"
            )
        (
            model,
            model_identifier,
            base_model_identity_sha256,
            dataset,
            split,
            split_sha256,
            evaluated_ids_sha256,
            n_full_split_examples,
            method,
            train_k,
            support,
            catalog_scope,
            catalog_sha256,
            generation_catalog_sha256,
            training_artifact_content_sha256,
            result_family,
            protocol,
            decoding_signature,
        ) = key
        item: Dict[str, Any] = {
            "model": model,
            "model_identifier": model_identifier,
            "base_model_identity_sha256": base_model_identity_sha256,
            "dataset": dataset,
            "split": split,
            "split_sha256": split_sha256,
            "evaluated_ids_sha256": evaluated_ids_sha256,
            "n_full_split_examples": int(n_full_split_examples),
            "method": method,
            "train_neg_num": train_k,
            "lambda_support": support,
            "catalog_scope": catalog_scope,
            "catalog_sha256": catalog_sha256,
            "generation_catalog_sha256": generation_catalog_sha256,
            "training_artifact_content_sha256": training_artifact_content_sha256,
            "training_family": next(iter(training_families)),
            "training_control_signature_sha256": next(iter(control_signatures)),
            "sft_initialization_design": initialization_design,
            "result_family": result_family,
            "protocol": protocol,
            "decoding_signature": decoding_signature,
            "n_seeds": len(group),
            "experimental_training_signature_sha256": next(
                iter(experiment_signatures)
            ),
            "binding_strength": next(iter(binding_strengths)),
        }
        for metric in metric_names:
            if not all(metric in row for row in group):
                raise ValueError(f"Core metric {metric!r} missing in group {key}")
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_sd"] = stdev(values) if len(values) > 1 else ""
        for metric in optional_metric_names:
            present = [metric in row for row in group]
            if any(present) and not all(present):
                raise ValueError(
                    f"Optional metric {metric!r} is inconsistent across seeds in group {key}"
                )
            if all(present):
                values = [float(row[metric]) for row in group]
                item[f"{metric}_mean"] = mean(values)
                item[f"{metric}_sd"] = stdev(values) if len(values) > 1 else ""
        output.append(item)
    return output


def run_join_key(row: Mapping[str, Any]) -> Tuple[str, ...]:
    return (
        str(row.get("model", "")),
        str(row["model_identifier"]),
        str(row["base_model_identity_sha256"]),
        str(row["dataset"]),
        str(row["split"]),
        str(row["split_sha256"]),
        str(row["evaluated_ids_sha256"]),
        str(row["n_full_split_examples"]),
        str(row["method"]),
        str(row["seed"]),
        str(row["train_neg_num"]),
        str(row.get("lambda_support", "")),
        str(row["policy_adapter_sha256"]),
        str(row["policy_training_run_sha256"]),
        str(row["policy_manifest_sha256"]),
        str(row["experimental_training_signature_sha256"]),
        str(row["binding_strength"]),
        str(row["training_family"]),
        str(row["sft_initialization_adapter_sha256"]),
        str(row["sft_initialization_training_seed"]),
        str(row["training_artifact_content_sha256"]),
        str(row["training_control_signature_sha256"]),
        str(row["catalog_scope"]),
        str(row["catalog_sha256"]),
        str(row["generation_catalog_sha256"]),
    )


def joined_ranking_greedy(
    runs: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ranking: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    greedy: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for row in runs:
        if not is_selected(row):
            continue
        key = run_join_key(row)
        target = None
        if row["protocol"] == "candidate_ranking":
            target = ranking
        elif row["protocol"] == "free_greedy":
            target = greedy
        if target is not None:
            if key in target:
                raise ValueError(f"Duplicate run for join key/protocol: {key}")
            target[key] = row
    only_ranking = sorted(set(ranking) - set(greedy))
    only_greedy = sorted(set(greedy) - set(ranking))
    joined = []
    for key in sorted(set(ranking) & set(greedy)):
        item = dict(ranking[key])
        item.update({f"greedy_{name}": value for name, value in greedy[key].items()})
        joined.append(item)
    return joined, {
        "n_ranking_runs": len(ranking),
        "n_greedy_runs": len(greedy),
        "n_joined_runs": len(joined),
        "only_ranking": [list(key) for key in only_ranking],
        "only_greedy": [list(key) for key in only_greedy],
    }


def choose_ood_metric(joined: Sequence[Mapping[str, Any]]) -> Tuple[str, str]:
    options = [
        ("greedy_entity_catalog_ood_top1", "Adjudicated Catalog-OOD@1 ↓"),
        ("greedy_canonical_catalog_violation_top1", "Canonical Catalog Violation@1 ↓"),
        ("greedy_strict_catalog_violation_top1", "Strict Catalog Violation@1 ↓"),
        ("greedy_strict_slate_violation_top1", "Candidate-Slate Violation@1 ↓"),
    ]
    for metric, label in options:
        if joined and all(metric in row for row in joined):
            return metric, label
    raise ValueError("No common greedy catalog-violation metric for Pareto/K plots")


def plot_pareto(joined: Sequence[Dict[str, Any]], output: Path) -> None:
    if not joined:
        return
    x_metric, x_label = choose_ood_metric(joined)
    groups: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in joined:
        groups[(
            row["model"], row["model_identifier"], row["dataset"], row["split"],
            row["split_sha256"],
            row["catalog_scope"], row["catalog_sha256"],
            row["generation_catalog_sha256"], row["method"],
            row["train_neg_num"], str(row.get("lambda_support", "")),
            str(row.get("greedy_decoding_signature", "")),
        )].append(row)
    fig, axis = plt.subplots(figsize=(6.4, 4.5))
    for (
        model, _model_identifier, dataset, split, _split_hash,
        catalog_scope, _catalog_hash,
        generation_catalog_hash, method, train_k, support, decoding_signature
    ), group in sorted(groups.items()):
        xs = [float(row[x_metric]) for row in group]
        ys = [float(row["ndcg_at_10"]) for row in group]
        axis.errorbar(
            mean(xs), mean(ys),
            xerr=stdev(xs) if len(xs) > 1 else None,
            yerr=stdev(ys) if len(ys) > 1 else None,
            marker="o", capsize=3,
            label=(
                f"{model}/{dataset}/{split}/{catalog_scope}: {method} "
                f"(K={train_k}, λ={support or '0'}, "
                f"gen-cat={generation_catalog_hash[:8]}, "
                f"decode={hashlib.sha256(decoding_signature.encode()).hexdigest()[:8]})"
            ),
        )
    axis.set_xlabel(x_label)
    axis.set_ylabel("Candidate Policy NDCG@10 ↑")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_pareto.pdf")
    fig.savefig(output / "fig_pareto.png", dpi=220)
    plt.close(fig)


def plot_k_robustness(joined: Sequence[Dict[str, Any]], output: Path) -> None:
    usable = [row for row in joined if row["train_neg_num"] != "n/a"]
    if not usable:
        return
    x_metric, x_label = choose_ood_metric(usable)
    groups: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in usable:
        groups[(
            row["model"], row["model_identifier"], row["dataset"], row["split"],
            row["split_sha256"], row["catalog_scope"],
            row["catalog_sha256"], row["generation_catalog_sha256"],
            row["method"], str(row.get("lambda_support", "")),
            str(row.get("greedy_decoding_signature", "")),
            str(row["train_neg_num"]),
        )].append(row)
    series = sorted({key[:-1] for key in groups})
    usable_series = []
    for series_key in series:
        ks = sorted(int(key[-1]) for key in groups if key[:-1] == series_key)
        if len(ks) >= 2:
            usable_series.append((series_key, ks))
    if not usable_series:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for series_key, ks in usable_series:
        (
            model, _model_identifier, dataset, split, _split_hash,
            catalog_scope, _catalog_hash,
            generation_catalog_hash, method, support, decoding_signature,
        ) = series_key
        for axis, metric, label in (
            (axes[0], x_metric, x_label),
            (axes[1], "ndcg_at_10", "Candidate Policy NDCG@10 ↑"),
        ):
            values = [
                mean(float(row[metric]) for row in groups[series_key + (str(k),)])
                for k in ks
            ]
            errors = [
                stdev(float(row[metric]) for row in groups[series_key + (str(k),)])
                if len(groups[series_key + (str(k),)]) > 1 else 0.0
                for k in ks
            ]
            axis.errorbar(ks, values, yerr=errors, marker="o", capsize=3,
                          label=(f"{model}/{dataset}/{split}/{catalog_scope}: "
                                 f"{method} (λ={support or '0'}, "
                                 f"gen-cat={generation_catalog_hash[:8]}, "
                                 f"decode={hashlib.sha256(decoding_signature.encode()).hexdigest()[:8]})"))
            axis.set_xlabel("Number of training negatives K")
            axis.set_ylabel(label)
            axis.set_xticks(ks)
            axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_k_robustness.pdf")
    fig.savefig(output / "fig_k_robustness.png", dpi=220)
    plt.close(fig)


def plot_first_exit(registry: Sequence[Dict[str, str]], output: Path) -> None:
    positions: Dict[str, List[int | None]] = defaultdict(list)
    for row in registry:
        path = row.get("per_example_csv", "")
        if row["protocol"] != "free_greedy" or not path or not is_selected(row):
            continue
        per_example_path = Path(path).expanduser().resolve()
        payload = json.loads(
            Path(row["metrics_json"]).expanduser().resolve().read_text(encoding="utf-8")
        )
        expected_hash = payload.get("output_integrity", {}).get(
            "per_example_csv_sha256"
        )
        generation_catalog_hash = str(
            payload.get("generation_catalog_sha256")
            or payload.get("catalog_sha256")
            or ""
        )
        split_hash = str(payload.get("split_sha256") or "")
        base_model = payload.get("base_model_provenance")
        model_identity = (
            str(base_model.get("identity_sha256") or "")
            if isinstance(base_model, dict)
            else ""
        )
        if not split_hash or not model_identity:
            raise ValueError(
                f"First-exit plot lacks split/model identity: {row['metrics_json']}"
            )
        if not expected_hash or sha256_file(per_example_path) != expected_hash:
            raise ValueError(
                f"First-exit CSV is missing a verified metrics hash: {per_example_path}"
            )
        with per_example_path.open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
            signatures = {
                str(record.get("decoding_signature", "")).strip()
                for record in records
            }
            if "" in signatures or len(signatures) != 1:
                raise ValueError(
                    f"First-exit CSV decoding signature is missing/inconsistent: {path}"
                )
            decoding_hash = hashlib.sha256(
                next(iter(signatures)).encode("utf-8")
            ).hexdigest()[:8]
            for record in records:
                raw = record.get("first_exit_token_position_top1", "")
                label = (
                    f"{row['model']}/{row['dataset']}/{row['split']}/"
                    f"{row['catalog_scope']}:{row['catalog_sha256'][:8]}: "
                    f"{row['method']} (K={row['train_neg_num']}, "
                    f"λ={row.get('lambda_support', '') or '0'}, "
                    f"gen-cat={generation_catalog_hash[:8]}, "
                    f"split={split_hash[:8]}, "
                    f"model={model_identity[:8]}, "
                    f"decode={decoding_hash})"
                )
                positions[label].append(int(float(raw)) if raw not in {"", "None"} else None)
    if not positions:
        return
    max_position = max(
        (value for values in positions.values() for value in values if value is not None),
        default=1,
    )
    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    for label, values in sorted(positions.items()):
        xs = list(range(1, max_position + 1))
        ys = [sum(value is not None and value <= x for value in values) / len(values) for x in xs]
        axis.step(xs, ys, where="post", label=label)
    axis.set_xlabel("Generated-token position (one-based)")
    axis.set_ylabel("P(first trie exit ≤ position)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_first_exit_cdf.pdf")
    fig.savefig(output / "fig_first_exit_cdf.png", dpi=220)
    plt.close(fig)


def plot_training_dynamics(registry: Sequence[Dict[str, str]], output: Path) -> None:
    keys = ["eval_support/mass", "eval_rewards/min_margin", "eval_displacement/chosen_ratio"]
    labels = ["Valid next-token mass ↑", "Minimum reward margin ↑", "Chosen log-ratio"]
    histories: Dict[str, Dict[str, List[Tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    seen_paths = set()
    for row in registry:
        raw_path = row.get("trainer_state", "")
        if not raw_path or not is_selected(row):
            continue
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if path in seen_paths:
            continue
        seen_paths.add(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        result_payload = json.loads(
            Path(row["metrics_json"]).expanduser().resolve().read_text(encoding="utf-8")
        )
        generation_catalog_hash = str(
            result_payload.get("generation_catalog_sha256")
            or result_payload.get("catalog_sha256")
            or ""
        )
        label = (
            f"{row['model']}/{row['dataset']}/{row['catalog_scope']}/"
            f"gen-cat={generation_catalog_hash[:8]}: {row['method']} "
            f"(K={row['train_neg_num']}, λ={row.get('lambda_support', '') or '0'})"
        )
        for entry in payload.get("log_history", []):
            if "step" not in entry:
                continue
            for key in keys:
                if key in entry:
                    histories[label][key].append((int(entry["step"]), float(entry[key])))
    if not histories:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    for label, by_key in sorted(histories.items()):
        for axis, key in zip(axes, keys):
            points: Dict[int, List[float]] = defaultdict(list)
            for step, value in by_key[key]:
                points[step].append(value)
            xs = sorted(points)
            if xs:
                axis.plot(xs, [mean(points[x]) for x in xs], label=label)
    for axis, label in zip(axes, labels):
        axis.set_xlabel("Training step")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_training_dynamics.pdf")
    fig.savefig(output / "fig_training_dynamics.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--allow_incomplete_pairs",
        action="store_true",
        help="Allow ranking/greedy run mismatches; missing pairs are still written to JSON.",
    )
    args = parser.parse_args()
    if not str(args.output_dir).strip():
        raise ValueError("output_dir expanded to an empty string")
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    build_status_path = output / "paper_build_status.json"
    for name in KNOWN_PAPER_OUTPUTS:
        path = output / name
        if path.is_file():
            path.unlink()
    build_status_path.write_text(
        json.dumps(
            {
                "completed": False,
                "status": "paper_build_in_progress",
                "registry": str(Path(args.registry).expanduser().resolve()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    registry = read_registry(Path(args.registry).expanduser().resolve())
    runs = load_runs(registry)
    write_csv(output / "run_level_metrics.csv", runs)
    ranking_table = aggregate(
        runs, "candidate_ranking", ["candidate_ranking"], RANKING_METRICS
    )
    greedy_table = aggregate(
        runs,
        "free_generation",
        ["free_greedy"],
        GREEDY_METRICS,
        GREEDY_OPTIONAL_METRICS,
    )
    stress_table = aggregate(
        runs,
        "free_generation",
        ["nucleus_sample10"],
        STRESS_METRICS,
        STRESS_OPTIONAL_METRICS,
    )
    beam_table = aggregate(
        runs,
        "free_generation",
        ["free_beam10", "constrained_beam10"],
        GREEDY_METRICS + STRESS_METRICS,
        GREEDY_OPTIONAL_METRICS + STRESS_OPTIONAL_METRICS,
    )
    write_csv(output / "table_ranking.csv", ranking_table)
    write_csv(output / "table_hallucination_greedy.csv", greedy_table)
    write_csv(output / "table_sampling_stress.csv", stress_table)
    write_csv(output / "table_beam_diagnostic.csv", beam_table)
    write_latex_table(
        output / "table_ranking.tex",
        ranking_table,
        [
            ("overall_accuracy", "Acc. $\\uparrow$"),
            ("hr_at_3", "HR@3 $\\uparrow$"),
            ("hr_at_5", "HR@5 $\\uparrow$"),
            ("hr_at_10", "HR@10 $\\uparrow$"),
            ("ndcg_at_10", "NDCG@10 $\\uparrow$"),
            ("mrr", "MRR $\\uparrow$"),
        ],
    )
    write_latex_table(
        output / "table_hallucination_greedy.tex",
        greedy_table,
        [
            ("strict_correct_top1", "Exact $\\uparrow$"),
            ("strict_wrong_in_slate_top1", "Wrong-slate $\\downarrow$"),
            ("strict_slate_violation_top1", "Slate violation $\\downarrow$"),
            ("strict_in_catalog_outside_slate_top1", "Catalog-outside $\\downarrow$"),
            ("strict_catalog_violation_top1", "Strict violation $\\downarrow$"),
            ("canonical_catalog_violation_top1", "Canonical violation $\\downarrow$"),
            ("entity_catalog_ood_top1", "Entity-OOD $\\downarrow$"),
            ("trajectory_support_loss_top1", "Support loss $\\downarrow$"),
            ("support_mass_mean_micro", "Support mass $\\uparrow$"),
        ],
    )
    write_latex_table(
        output / "table_sampling_stress.tex",
        stress_table,
        [
            ("strict_slate_violation_rate", "Slate viol. rate $\\downarrow$"),
            ("any_strict_slate_violation", "Any slate viol. $\\downarrow$"),
            ("strict_catalog_violation_rate", "Catalog viol. rate $\\downarrow$"),
            ("any_strict_catalog_violation", "Any catalog viol. $\\downarrow$"),
            ("canonical_catalog_violation_rate", "Canonical viol. rate $\\downarrow$"),
            ("entity_catalog_ood_rate", "Entity-OOD rate $\\downarrow$"),
            ("any_entity_catalog_ood", "Any Entity-OOD $\\downarrow$"),
            ("trajectory_support_loss_mean", "Support loss $\\downarrow$"),
        ],
    )
    joined, missing_pairs = joined_ranking_greedy(runs)
    (output / "missing_ranking_greedy_pairs.json").write_text(
        json.dumps(missing_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if (
        (missing_pairs["only_ranking"] or missing_pairs["only_greedy"])
        and not args.allow_incomplete_pairs
    ):
        raise ValueError(
            "Selected ranking/greedy runs are not fully paired; inspect "
            f"{output / 'missing_ranking_greedy_pairs.json'} or pass "
            "--allow_incomplete_pairs for a documented partial build"
        )
    write_csv(output / "joined_ranking_greedy_runs.csv", joined)
    plot_pareto(joined, output)
    plot_k_robustness(joined, output)
    plot_first_exit(registry, output)
    plot_training_dynamics(registry, output)
    produced = {
        name: sha256_file(output / name)
        for name in KNOWN_PAPER_OUTPUTS
        if (output / name).is_file()
    }
    build_status_path.write_text(
        json.dumps(
            {
                "completed": True,
                "status": "completed",
                "registry": str(Path(args.registry).expanduser().resolve()),
                "registry_sha256": sha256_file(
                    Path(args.registry).expanduser().resolve()
                ),
                "produced_file_sha256": produced,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote protocol-separated tables and figures to {output}")


if __name__ == "__main__":
    main()
