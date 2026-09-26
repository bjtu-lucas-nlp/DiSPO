#!/usr/bin/env python3
"""Protocol-aware evaluation for free recommendation generation.

This script intentionally does *not* compute candidate-ranking HR/NDCG/MRR.
Those metrics belong to ``scripts.evaluate_ranking``, where every item in the
slate is scored by response sequence log-probability (including EOS).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from difflib import get_close_matches
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from dehallucination_sdpo.data import (
    catalog_scope_from_manifest,
    load_catalog,
    read_records,
    sha256_file,
    sha256_json,
    validate_artifact_manifest,
    validate_training_artifact_manifest,
)
from dehallucination_sdpo.evaluation import (
    Adjudication,
    CatalogMatcher,
    canonicalize_title,
    entity_status_for_text,
    generation_partition,
    infer_generation_protocol,
    summarize_metrics,
)


TOP1_METRICS = [
    "strict_correct_top1",
    "strict_wrong_in_slate_top1",
    "strict_in_catalog_outside_slate_top1",
    "strict_catalog_violation_top1",
    "strict_slate_violation_top1",
    "canonical_correct_top1",
    "canonical_wrong_in_slate_top1",
    "canonical_in_catalog_outside_slate_top1",
    "canonical_catalog_violation_top1",
    "canonical_slate_violation_top1",
    "trajectory_support_loss_top1",
    "trajectory_support_loss_per_prefix_top1",
    "support_mass_mean_top1",
    "support_hazard_max_top1",
    "support_hazard_mean_top1",
]


ORDER_INVARIANT_METRICS = [
    "strict_ground_truth_frequency",
    "any_strict_ground_truth",
    "canonical_ground_truth_frequency",
    "any_canonical_ground_truth",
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
    "complete_item_token_rate",
    "trajectory_support_loss_mean",
    "trajectory_support_loss_per_prefix_macro",
    "trajectory_support_loss_per_prefix_micro",
    "support_mass_mean_macro",
    "support_mass_mean_micro",
    "support_hazard_max_macro",
    "support_hazard_mean_macro",
    "support_hazard_mean_micro",
    "trie_exit_rate",
    "any_trie_exit",
    "trie_generation_catalog_string_disagreement_rate",
    "entity_catalog_ood_lower_bound",
    "entity_catalog_ood_upper_bound",
    "fabricated_item_lower_bound",
    "fabricated_item_upper_bound",
    "entity_resolution_rate",
]


OPTIONAL_ORDER_INVARIANT_METRICS = [
    "terminated_with_eos_rate",
    "reached_max_new_tokens_rate",
    "entity_catalog_ood_rate",
    "any_entity_catalog_ood",
    "fabricated_item_rate",
    "any_fabricated_item",
    "format_invalid_rate",
    "any_format_invalid",
]


OPTIONAL_TOP1_METRICS = [
    "entity_catalog_ood_top1",
    "fabricated_item_top1",
    "format_invalid_top1",
]


def metric_names_for_protocol(
    protocol: str,
    rows: Sequence[Mapping[str, Any]],
) -> List[str]:
    """Select summary metrics without assigning an arbitrary top-1 to samples."""

    is_sampling = protocol.startswith(("nucleus_sample", "ancestral_sample"))
    names = list(ORDER_INVARIANT_METRICS)
    if not is_sampling:
        names = list(TOP1_METRICS) + names
    names.extend(
        metric
        for metric in OPTIONAL_ORDER_INVARIANT_METRICS
        if all(metric in row for row in rows)
    )
    if not is_sampling:
        names.extend(
            metric
            for metric in OPTIONAL_TOP1_METRICS
            if all(metric in row for row in rows)
        )
    return names

REVIEW_FIELDS = [
    "canonical_text",
    "representative_text",
    "occurrence_count",
    "example_count_lower_bound",
    "example_ids",
    "raw_variants",
    "top_catalog_suggestions_not_labels",
    "entity_status",
    "matched_catalog_title",
    "format_status",
    "annotator",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument(
        "--artifact_dir",
        default="",
        help="Used to recover user_id/catalog provenance for older prediction files.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=0, help="0 uses every generated output")
    parser.add_argument("--expected_protocol", default="")
    parser.add_argument("--adjudications", default="")
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--bootstrap_batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--max_review_suggestions", type=int, default=500)
    parser.add_argument("--allow_incomplete", action="store_true")
    parser.add_argument("--allow_catalog_mismatch", action="store_true")
    parser.add_argument(
        "--catalog_scope",
        default="",
        help=(
            "Required when --allow_catalog_mismatch is used; short label such as "
            "authoritative or observed_union for the external evaluation catalog."
        ),
    )
    return parser.parse_args()


def load_adjudications(path: str, matcher: CatalogMatcher) -> Dict[str, Adjudication]:
    if not path:
        return {}
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        records = list(reader)
        fieldnames = set(reader.fieldnames or [])
    required = {"canonical_text", "entity_status", "matched_catalog_title", "format_status"}
    missing = required - fieldnames
    if missing:
        raise ValueError(f"Adjudication CSV is empty or missing columns: {sorted(missing)}")
    output: Dict[str, Adjudication] = {}
    for row_number, row in enumerate(records, 2):
        raw_status = str(row.get("entity_status", "")).strip()
        if not raw_status:
            continue
        key = canonicalize_title(row.get("canonical_text", ""))
        decision = Adjudication(
            entity_status=raw_status,
            matched_catalog_title=str(row.get("matched_catalog_title", "")).strip(),
            format_status=str(row.get("format_status", "")).strip(),
            annotator=str(row.get("annotator", "")).strip(),
            notes=str(row.get("notes", "")).strip(),
        )
        if key in output and output[key] != decision:
            raise ValueError(f"{source}:{row_number}: conflicting decision for {key!r}")
        output[key] = decision
    matcher.validate_adjudications(output)
    return output


def _required_diagnostic(beam: Mapping[str, Any], key: str) -> Any:
    if key in beam and beam[key] is not None:
        return beam[key]
    raise ValueError(f"Generated output is missing required diagnostic {key!r}")


def evaluate_row(
    row: Mapping[str, Any],
    matcher: CatalogMatcher | set[str],
    top_k: int,
    adjudications: Mapping[str, Adjudication] | None = None,
    trie_matcher: CatalogMatcher | None = None,
) -> Dict[str, Any]:
    """Evaluate one prompt; exposed as a pure function for regression tests."""

    if isinstance(matcher, set):
        matcher = CatalogMatcher(matcher)
    trie_matcher = trie_matcher or matcher
    decisions = adjudications or {}
    example_id = str(row.get("id", "")).strip()
    if not example_id:
        raise ValueError("Prediction ID is empty")
    beams = list(row.get("beams", []))
    if top_k <= 0:
        top_k = len(beams)
    if len(beams) < top_k:
        raise ValueError(f"{example_id}: requested {top_k} outputs but found {len(beams)}")
    beams = beams[:top_k]
    if not beams:
        raise ValueError(f"{example_id}: beams are empty")
    texts = [str(beam.get("text", "")).strip() for beam in beams]
    candidates = [str(value).strip() for value in row.get("candidates", [])]
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError(f"{example_id}: candidate slate is empty or duplicated")
    ground_truth = str(row.get("ground_truth", "")).strip()
    if candidates.count(ground_truth) != 1:
        raise ValueError(f"{example_id}: ground truth must occur exactly once in candidates")
    missing_slate_titles = sorted(
        {title for title in candidates if not matcher.strict_contains(title)}
    )
    if missing_slate_titles:
        raise ValueError(
            f"{example_id}: evaluation catalog does not strictly contain every slate "
            f"title; first={missing_slate_titles[:3]}"
        )

    strict_partitions = [
        generation_partition(text, ground_truth, candidates, matcher, canonical=False)
        for text in texts
    ]
    canonical_partitions = [
        generation_partition(text, ground_truth, candidates, matcher, canonical=True)
        for text in texts
    ]
    strict_catalog_violation = [not matcher.strict_contains(text) for text in texts]
    canonical_catalog_violation = [not matcher.canonical_contains(text) for text in texts]
    trie_catalog_string_violation = [
        not trie_matcher.strict_contains(text) for text in texts
    ]
    strict_slate = set(candidates)
    canonical_slate = {canonicalize_title(value) for value in candidates}
    strict_slate_violation = [text not in strict_slate for text in texts]
    canonical_slate_violation = [
        canonicalize_title(text) not in canonical_slate for text in texts
    ]

    completed: List[bool] = []
    support_losses: List[float] = []
    support_masses: List[float] = []
    support_hazard_maxima: List[float] = []
    support_hazard_means: List[float] = []
    support_per_prefix: List[float] = []
    all_prefix_masses: List[float] = []
    exited: List[bool] = []
    exit_positions: List[int | None] = []
    terminated: List[bool] = []
    reached_limit: List[bool] = []
    optional_termination_complete = True
    for beam in beams:
        completed_value = _required_diagnostic(beam, "completed_item_tokens")
        loss_value = _required_diagnostic(beam, "trajectory_support_loss")
        mass_value = _required_diagnostic(beam, "support_mass_mean")
        hazard_max_value = _required_diagnostic(beam, "support_hazard_max")
        exited_value = _required_diagnostic(beam, "exited")
        completed.append(bool(completed_value))
        support_losses.append(float(loss_value))
        support_masses.append(float(mass_value))
        prefix_masses = [float(value) for value in beam.get("prefix_support_masses", [])]
        prefix_count = len(prefix_masses)
        if prefix_count <= 0:
            raise ValueError("prefix_support_masses is empty or missing")
        if any(value < 0.0 or value > 1.0 for value in prefix_masses):
            raise ValueError("prefix_support_masses must lie in [0, 1]")
        derived_mass = mean(prefix_masses)
        derived_hazard_max = max(1.0 - value for value in prefix_masses)
        derived_hazard_mean = mean([1.0 - value for value in prefix_masses])
        if abs(float(mass_value) - derived_mass) > 1e-5:
            raise ValueError("support_mass_mean disagrees with prefix_support_masses")
        if abs(float(hazard_max_value) - derived_hazard_max) > 1e-5:
            raise ValueError("support_hazard_max disagrees with prefix_support_masses")
        if beam.get("support_hazard_mean") is not None and abs(
            float(beam["support_hazard_mean"]) - derived_hazard_mean
        ) > 1e-5:
            raise ValueError("support_hazard_mean disagrees with prefix_support_masses")
        support_hazard_maxima.append(derived_hazard_max)
        support_hazard_means.append(derived_hazard_mean)
        all_prefix_masses.extend(prefix_masses)
        support_per_prefix.append(float(loss_value) / prefix_count)
        exited.append(bool(exited_value))
        position = beam.get("exit_position")
        if bool(exited_value) != (position is not None):
            raise ValueError("exited and exit_position diagnostics are inconsistent")
        if bool(completed_value) and bool(exited_value):
            raise ValueError("A trajectory cannot be both completed_item and exited")
        exit_positions.append(int(position) + 1 if position is not None else None)
        if "terminated_with_eos" in beam and "reached_max_new_tokens" in beam:
            terminated_value = bool(beam["terminated_with_eos"])
            reached_limit_value = bool(beam["reached_max_new_tokens"])
            if terminated_value and reached_limit_value:
                raise ValueError("A trajectory cannot both terminate with EOS and hit max_new_tokens")
            terminated.append(terminated_value)
            reached_limit.append(reached_limit_value)
        else:
            optional_termination_complete = False

    entity_statuses: List[str] = []
    format_statuses: List[str] = []
    for text in texts:
        entity_status, format_status = entity_status_for_text(text, matcher, decisions)
        entity_statuses.append(entity_status)
        format_statuses.append(format_status)
    entity_resolved = [status not in {"unreviewed", "ambiguous"} for status in entity_statuses]
    entity_ood = [
        status in {"real_outside_catalog", "fabricated"} for status in entity_statuses
    ]
    fabricated = [status == "fabricated" for status in entity_statuses]
    unresolved = [not value for value in entity_resolved]

    result: Dict[str, Any] = {
        "id": example_id,
        "user_id": str(row.get("user_id", "")).strip() or example_id,
        "protocol": str(row.get("decode_protocol", row.get("decode_mode", ""))),
        "num_outputs": len(texts),
        "top1_text": texts[0],
        "ground_truth": ground_truth,
        "strict_top1_partition": strict_partitions[0],
        "canonical_top1_partition": canonical_partitions[0],
        "top1_entity_status": entity_statuses[0],
        "top1_format_status": format_statuses[0],
        "first_exit_token_position_top1": exit_positions[0],
    }
    for prefix, partition in (
        ("strict", strict_partitions[0]),
        ("canonical", canonical_partitions[0]),
    ):
        for category in (
            "correct",
            "wrong_in_slate",
            "in_catalog_outside_slate",
            "catalog_violation",
        ):
            result[f"{prefix}_{category}_top1"] = float(partition == category)

    strict_truth = [text == ground_truth for text in texts]
    canonical_truth = [
        canonicalize_title(text) == canonicalize_title(ground_truth) for text in texts
    ]
    result.update(
        {
            "strict_ground_truth_frequency": sum(strict_truth) / len(texts),
            "any_strict_ground_truth": float(any(strict_truth)),
            "canonical_ground_truth_frequency": sum(canonical_truth) / len(texts),
            "any_canonical_ground_truth": float(any(canonical_truth)),
            "strict_slate_violation_top1": float(strict_slate_violation[0]),
            "strict_slate_violation_rate": sum(strict_slate_violation) / len(texts),
            "any_strict_slate_violation": float(any(strict_slate_violation)),
            "canonical_slate_violation_top1": float(canonical_slate_violation[0]),
            "canonical_slate_violation_rate": sum(canonical_slate_violation) / len(texts),
            "any_canonical_slate_violation": float(any(canonical_slate_violation)),
            "strict_catalog_violation_rate": sum(strict_catalog_violation) / len(texts),
            "any_strict_catalog_violation": float(any(strict_catalog_violation)),
            "canonical_catalog_violation_rate": sum(canonical_catalog_violation) / len(texts),
            "any_canonical_catalog_violation": float(any(canonical_catalog_violation)),
            "strict_unique_output_fraction": len(set(texts)) / len(texts),
            "canonical_unique_output_fraction": (
                len({canonicalize_title(text) for text in texts}) / len(texts)
            ),
            "complete_item_token_rate": sum(completed) / len(completed),
            "trajectory_support_loss_top1": support_losses[0],
            "trajectory_support_loss_mean": mean(support_losses),
            "trajectory_support_loss_per_prefix_top1": support_per_prefix[0],
            "trajectory_support_loss_per_prefix_macro": mean(support_per_prefix),
            "trajectory_support_loss_per_prefix_micro": (
                sum(support_losses) / len(all_prefix_masses)
            ),
            "support_prefix_count": float(len(all_prefix_masses)),
            "trajectory_support_loss_sum": sum(support_losses),
            "support_mass_sum": sum(all_prefix_masses),
            "support_hazard_sum": sum(1.0 - value for value in all_prefix_masses),
            "support_mass_mean_top1": support_masses[0],
            "support_mass_mean_macro": mean(support_masses),
            "support_mass_mean_micro": mean(all_prefix_masses),
            "support_hazard_max_top1": support_hazard_maxima[0],
            "support_hazard_max_macro": mean(support_hazard_maxima),
            "support_hazard_mean_top1": support_hazard_means[0],
            "support_hazard_mean_macro": mean(support_hazard_means),
            "support_hazard_mean_micro": mean(
                [1.0 - value for value in all_prefix_masses]
            ),
            "trie_exit_rate": sum(exited) / len(exited),
            "any_trie_exit": float(any(exited)),
            "trie_generation_catalog_string_disagreement_rate": (
                sum(
                    bool(a) != bool(b)
                    for a, b in zip(exited, trie_catalog_string_violation)
                )
                / len(exited)
            ),
            "entity_catalog_ood_lower_bound": sum(entity_ood) / len(texts),
            "entity_catalog_ood_upper_bound": (
                sum(entity_ood) + sum(unresolved)
            ) / len(texts),
            "fabricated_item_lower_bound": sum(fabricated) / len(texts),
            "fabricated_item_upper_bound": (
                sum(fabricated) + sum(unresolved)
            ) / len(texts),
            "entity_resolution_rate": sum(entity_resolved) / len(texts),
        }
    )
    if optional_termination_complete:
        result["terminated_with_eos_rate"] = sum(terminated) / len(terminated)
        result["reached_max_new_tokens_rate"] = sum(reached_limit) / len(reached_limit)
    if all(entity_resolved):
        result["entity_catalog_ood_top1"] = float(entity_ood[0])
        result["entity_catalog_ood_rate"] = sum(entity_ood) / len(entity_ood)
        result["any_entity_catalog_ood"] = float(any(entity_ood))
        result["fabricated_item_top1"] = float(fabricated[0])
        result["fabricated_item_rate"] = sum(fabricated) / len(fabricated)
        result["any_fabricated_item"] = float(any(fabricated))
    if all(status in {"valid", "invalid"} for status in format_statuses):
        invalid_format = [status == "invalid" for status in format_statuses]
        result["format_invalid_top1"] = float(invalid_format[0])
        result["format_invalid_rate"] = sum(invalid_format) / len(invalid_format)
        result["any_format_invalid"] = float(any(invalid_format))

    strict_sum = sum(
        result[f"strict_{category}_top1"]
        for category in (
            "correct",
            "wrong_in_slate",
            "in_catalog_outside_slate",
            "catalog_violation",
        )
    )
    canonical_sum = sum(
        result[f"canonical_{category}_top1"]
        for category in (
            "correct",
            "wrong_in_slate",
            "in_catalog_outside_slate",
            "catalog_violation",
        )
    )
    if strict_sum != 1.0 or canonical_sum != 1.0:
        raise AssertionError("Generation outcome partition is not mutually exclusive")
    for prefix, partitions, catalog_flags, slate_flags in (
        (
            "strict",
            strict_partitions,
            strict_catalog_violation,
            strict_slate_violation,
        ),
        (
            "canonical",
            canonical_partitions,
            canonical_catalog_violation,
            canonical_slate_violation,
        ),
    ):
        if any(
            (partition == "catalog_violation") != bool(catalog_flag)
            for partition, catalog_flag in zip(partitions, catalog_flags)
        ):
            raise AssertionError(f"{prefix} catalog membership/partition disagreement")
        if any(
            bool(slate_flag)
            != (partition in {"in_catalog_outside_slate", "catalog_violation"})
            for partition, slate_flag in zip(partitions, slate_flags)
        ):
            raise AssertionError(f"{prefix} slate membership/partition disagreement")
    return result


def build_review_queue(
    raw_rows: Sequence[Mapping[str, Any]],
    top_k: int,
    matcher: CatalogMatcher,
    adjudications: Mapping[str, Adjudication],
    max_suggestions: int,
) -> List[Dict[str, Any]]:
    occurrences: Dict[str, Counter[str]] = defaultdict(Counter)
    examples: Dict[str, List[str]] = defaultdict(list)
    for row in raw_rows:
        beams = list(row.get("beams", []))[:top_k]
        for beam in beams:
            text = str(beam.get("text", "")).strip()
            key = canonicalize_title(text)
            if key in matcher.canonical:
                continue
            occurrences[key][text] += 1
            if len(examples[key]) < 20:
                examples[key].append(str(row.get("id", "")))
    ordered = sorted(occurrences, key=lambda key: (-sum(occurrences[key].values()), key))
    rows = []
    for index, key in enumerate(ordered):
        variants = occurrences[key]
        representative = variants.most_common(1)[0][0]
        suggestions = ""
        if index < max_suggestions:
            suggestions = json.dumps(
                get_close_matches(representative, matcher.titles, n=5, cutoff=0.25),
                ensure_ascii=False,
            )
        decision = adjudications.get(key)
        rows.append(
            {
                "canonical_text": key,
                "representative_text": representative,
                "occurrence_count": sum(variants.values()),
                "example_count_lower_bound": len(set(examples[key])),
                "example_ids": json.dumps(examples[key], ensure_ascii=False),
                "raw_variants": json.dumps(dict(variants), ensure_ascii=False),
                "top_catalog_suggestions_not_labels": suggestions,
                "entity_status": decision.entity_status if decision else "",
                "matched_catalog_title": decision.matched_catalog_title if decision else "",
                "format_status": decision.format_status if decision else "",
                "annotator": decision.annotator if decision else "",
                "notes": decision.notes if decision else "",
            }
        )
    return rows


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    resolved_fields: List[str] = list(fieldnames or [])
    seen = set()
    seen.update(resolved_fields)
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                resolved_fields.append(key)
    if not resolved_fields:
        raise ValueError("Cannot write a CSV without rows or fieldnames")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _artifact_rows(
    artifact_dir: str,
    config: Mapping[str, Any],
) -> Tuple[Dict[str, Mapping[str, Any]], Dict[str, Any], Path | None]:
    raw_path = artifact_dir or str(config.get("artifact_dir_resolved", ""))
    if not raw_path:
        raw_path = str(config.get("artifact_dir", ""))
    if not raw_path:
        return {}, {}, None
    artifact = Path(raw_path).expanduser().resolve()
    split = str(config.get("split", ""))
    split_path = artifact / f"{split}.jsonl"
    if not split_path.is_file():
        if artifact_dir:
            raise FileNotFoundError(split_path)
        return {}, {}, artifact
    rows = read_records(split_path)
    manifest_path = artifact / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    return {str(row["id"]): row for row in rows}, manifest, artifact


def main() -> None:
    args = parse_args()
    if args.top_k < 0 or args.bootstrap_samples <= 0 or args.bootstrap_batch_size <= 0:
        raise ValueError("top_k must be non-negative and bootstrap settings positive")
    if not str(args.output_dir).strip():
        raise ValueError("output_dir expanded to an empty string")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "evaluation_status.json"
    status_path.write_text(
        json.dumps(
            {
                "metric_schema_version": 3,
                "completed": False,
                "status": "evaluation_in_progress",
                "predictions": str(Path(args.predictions).expanduser().resolve()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    predictions = Path(args.predictions).expanduser().resolve()
    config_path = predictions.with_suffix(predictions.suffix + ".config.json")
    if not config_path.is_file() and not args.allow_incomplete:
        raise FileNotFoundError(
            f"Missing completion marker {config_path}; --allow_incomplete is debugging only"
        )
    generation_config_sha256 = sha256_file(config_path) if config_path.is_file() else None
    config = (
        json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    )
    if config_path.is_file() and sha256_file(config_path) != generation_config_sha256:
        raise RuntimeError("Generation completion config changed while it was being loaded")
    generation_schema = int(config.get("metric_schema_version", 0) or 0)
    if generation_schema >= 3:
        required_generation_fields = {
            "completed",
            "n_examples",
            "decode_mode",
            "decode_protocol",
            "num_beams",
            "num_return_sequences",
            "temperature",
            "top_p",
            "max_new_tokens",
            "max_prompt_length",
            "load_in_4bit",
            "diagnostic_micro_batch_size",
            "library_versions",
            "seed",
            "policy_adapter_provenance",
            "policy_training_run_provenance",
            "policy_training_compatibility",
            "base_model_provenance",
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
            "artifact_dir_resolved",
            "split",
            "dataset",
            "catalog_scope",
            "catalog_sha256",
            "split_sha256",
            "manifest_sha256",
            "predictions_sha256",
            "n_full_split_examples",
            "n_evaluated_examples",
            "evaluated_ids_sha256",
            "formal_evaluation_eligible",
        }
        missing_generation_fields = sorted(
            field for field in required_generation_fields if field not in config
        )
        if missing_generation_fields:
            raise ValueError(
                "Schema-v3 generation config is missing required provenance fields: "
                f"{missing_generation_fields}"
            )
    predictions_hash = sha256_file(predictions)
    raw = read_records(predictions)
    if sha256_file(predictions) != predictions_hash:
        raise RuntimeError("Predictions file changed while it was being loaded")
    if not raw:
        raise ValueError("No predictions")
    if not args.allow_incomplete:
        if not config.get("completed") or int(config.get("n_examples", -1)) != len(raw):
            raise ValueError("Predictions are incomplete or do not match generation config")
    configured_predictions_hash = str(config.get("predictions_sha256", ""))
    predictions_hash_verified = None
    if configured_predictions_hash:
        predictions_hash_verified = configured_predictions_hash == predictions_hash
        if not predictions_hash_verified:
            raise ValueError("Predictions file differs from its generation completion config")
    elif generation_schema >= 3:
        raise ValueError("Schema-v3 generation config is missing predictions_sha256")
    if (
        generation_schema >= 3
        and config.get("adapter_path")
        and not config.get("policy_adapter_provenance")
    ):
        raise ValueError("Schema-v3 generation config is missing policy adapter provenance")
    policy_adapter_provenance = config.get("policy_adapter_provenance")
    policy_training_provenance = config.get("policy_training_run_provenance")
    if config.get("adapter_path"):
        if not isinstance(policy_adapter_provenance, dict) or not str(
            policy_adapter_provenance.get("content_sha256", "")
        ):
            raise ValueError(
                "Schema-v3 formal evaluation requires a content-hashed local policy adapter"
            )
        if (
            not isinstance(policy_training_provenance, dict)
            or policy_training_provenance.get("found") is not True
            or policy_training_provenance.get("training_seed") is None
            or not policy_training_provenance.get("sha256")
        ):
            raise ValueError(
                "Schema-v3 formal evaluation requires the policy run_config and true "
                "training seed recorded at generation"
            )
        compatibility = config.get("policy_training_compatibility")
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
                "Schema-v3 generation did not fully verify policy/model/artifact binding"
            )
        generated_base_model = config.get("base_model_provenance")
        if not isinstance(generated_base_model, dict) or not generated_base_model.get(
            "identity_sha256"
        ):
            raise ValueError("Schema-v3 generation lacks a hashed base-model identity")
        if generated_base_model.get("weight_content_hashed") is not True:
            raise ValueError("Schema-v3 generation lacks base weight-content hashes")
    training_seed = (
        policy_training_provenance.get("training_seed")
        if isinstance(policy_training_provenance, dict)
        else None
    )
    policy_adapter_sha256 = (
        policy_adapter_provenance.get("content_sha256")
        if isinstance(policy_adapter_provenance, dict)
        else None
    )
    if config.get("training_seed") != training_seed:
        raise ValueError("Generation training_seed disagrees with its bound run_config")
    if config.get("policy_adapter_sha256") != policy_adapter_sha256:
        raise ValueError("Generation policy_adapter_sha256 disagrees with adapter provenance")
    experimental_training_signature_sha256 = (
        policy_training_provenance.get("experimental_training_signature_sha256")
        if isinstance(policy_training_provenance, dict)
        else None
    )
    binding_strength = (
        policy_training_provenance.get("binding_strength")
        if isinstance(policy_training_provenance, dict)
        else None
    )
    if config.get("experimental_training_signature_sha256") != (
        experimental_training_signature_sha256
    ):
        raise ValueError(
            "Generation experimental training signature disagrees with policy manifest"
        )
    if config.get("binding_strength") != binding_strength:
        raise ValueError("Generation binding strength disagrees with policy manifest")
    training_identity_source = (
        policy_training_provenance
        if isinstance(policy_training_provenance, dict)
        else {}
    )
    training_identity_fields = {
        "training_family": training_identity_source.get("training_family"),
        "training_neg_num": training_identity_source.get(
            "training_config", {}
        ).get("neg_num", "not_applicable"),
        "sft_initialization_adapter_sha256": training_identity_source.get(
            "sft_initialization_adapter_sha256"
        ),
        "sft_initialization_training_seed": training_identity_source.get(
            "sft_initialization_training_seed"
        ),
        "training_artifact_content_sha256": training_identity_source.get(
            "training_artifact_content_sha256"
        ),
        "training_control_signature_sha256": training_identity_source.get(
            "training_control_signature_sha256"
        ),
    }
    for field, value in training_identity_fields.items():
        if config.get(field) != value:
            raise ValueError(
                f"Generation {field} disagrees with the bound policy manifest"
            )
    generation_seed = int(config.get("seed"))
    protocol = infer_generation_protocol(config)
    if generation_schema >= 3 and str(config.get("decode_protocol")) != protocol:
        raise ValueError(
            "Schema-v3 decode_protocol disagrees with the actual generation parameters"
        )
    if args.expected_protocol and args.expected_protocol != protocol:
        raise ValueError(
            f"Expected protocol {args.expected_protocol!r}, but generation config is {protocol!r}"
        )
    configured_returns = int(config.get("num_return_sequences", 0))
    top_k = args.top_k or configured_returns
    if top_k <= 0:
        raise ValueError("Cannot infer top_k from generation config")
    if configured_returns and top_k != configured_returns:
        raise ValueError(
            "top_k must equal num_return_sequences. Taking only beam-1 from a beam-10 "
            "run is not equivalent to greedy decoding."
        )

    catalog_path = Path(args.catalog).expanduser().resolve()
    catalog_hash = sha256_file(catalog_path)
    generated_catalog_hash = str(config.get("catalog_sha256", ""))
    catalog_mismatch = bool(
        generated_catalog_hash and generated_catalog_hash != catalog_hash
    )
    if catalog_mismatch:
        if not args.allow_catalog_mismatch:
            raise ValueError(
                "Evaluation catalog differs from the trie catalog used at generation. "
                "Pass --allow_catalog_mismatch only for an explicitly documented "
                "authoritative-catalog re-evaluation."
            )
        if not args.catalog_scope.strip():
            raise ValueError(
                "--allow_catalog_mismatch requires explicit --catalog_scope so the "
                "external catalog cannot inherit the artifact's scope label"
    )
    matcher = CatalogMatcher(load_catalog(catalog_path))
    if sha256_file(catalog_path) != catalog_hash:
        raise RuntimeError("Evaluation catalog changed while it was being loaded")
    adjudications_path = (
        Path(args.adjudications).expanduser().resolve()
        if args.adjudications
        else None
    )
    adjudications_sha256 = (
        sha256_file(adjudications_path) if adjudications_path is not None else None
    )
    decisions = load_adjudications(args.adjudications, matcher)
    if (
        adjudications_path is not None
        and sha256_file(adjudications_path) != adjudications_sha256
    ):
        raise RuntimeError("Adjudication file changed while it was being loaded")

    source_rows, manifest, artifact = _artifact_rows(args.artifact_dir, config)
    if artifact is None or not source_rows:
        raise ValueError(
            "A readable frozen artifact split is required for prediction ID/label/slate checks"
        )
    split_hash_verified = None
    manifest_hash_verified = None
    initial_training_artifact_hashes = None
    if artifact is not None:
        split_path = artifact / f"{config.get('split', '')}.jsonl"
        manifest_path = artifact / "manifest.json"
        validated_manifest, artifact_hashes = validate_artifact_manifest(
            artifact,
            str(config.get("split", "")),
            full_split_count=len(source_rows),
        )
        if config.get("adapter_path"):
            _, initial_training_artifact_hashes = (
                validate_training_artifact_manifest(artifact)
            )
            bound_training_artifact_hashes = (
                policy_training_provenance.get("artifact_content_sha256")
                if isinstance(policy_training_provenance, dict)
                else None
            )
            if generation_schema >= 3 and (
                not isinstance(bound_training_artifact_hashes, dict)
                or bound_training_artifact_hashes
                != initial_training_artifact_hashes
            ):
                raise ValueError(
                    "Current train/validation/test/catalog content differs from the "
                    "manifest-bound training artifact"
                )
        manifest = validated_manifest
        if config.get("split_sha256") and split_path.is_file():
            split_hash_verified = sha256_file(split_path) == str(config["split_sha256"])
            if not split_hash_verified:
                raise ValueError("Evaluation split differs from the artifact used at generation")
        if config.get("manifest_sha256") and manifest_path.is_file():
            manifest_hash_verified = sha256_file(manifest_path) == str(config["manifest_sha256"])
            if not manifest_hash_verified:
                raise ValueError("Artifact manifest differs from the one used at generation")
        if config.get("catalog_sha256") and str(config["catalog_sha256"]) != artifact_hashes["catalog"]:
            raise ValueError("Artifact catalog differs from the one recorded at generation")
        if generation_schema >= 3:
            if split_hash_verified is not True or manifest_hash_verified is not True:
                raise ValueError(
                    "Schema-v3 artifact split/manifest hashes were not both verified"
                )
            if str(config.get("dataset")) != str(manifest.get("dataset")):
                raise ValueError("Generation dataset disagrees with the frozen manifest")
            if str(config.get("catalog_scope")) != catalog_scope_from_manifest(manifest):
                raise ValueError(
                    "Generation catalog_scope disagrees with the frozen manifest"
                )
        if not catalog_mismatch and args.catalog_scope.strip():
            supplied_scope = catalog_scope_from_manifest(
                {"catalog_scope": args.catalog_scope}
            )
            artifact_scope = catalog_scope_from_manifest(manifest)
            if supplied_scope != artifact_scope:
                raise ValueError(
                    "An equivalent evaluation catalog was given a conflicting scope: "
                    f"supplied={supplied_scope!r}, artifact={artifact_scope!r}"
                )
        expected_ids = list(source_rows)
        configured_max_samples = int(config.get("max_samples", 0) or 0)
        if configured_max_samples > 0:
            expected_ids = expected_ids[:configured_max_samples]
        if len(expected_ids) != int(config.get("n_examples", len(expected_ids))):
            raise ValueError("Generation n_examples/max_samples disagree with artifact split")
        evaluated_ids_sha256 = sha256_json(expected_ids)
        if str(config.get("evaluated_ids_sha256", "")) != evaluated_ids_sha256:
            raise ValueError("Generation evaluated-ID hash disagrees with artifact slice")
        if int(config.get("n_full_split_examples", -1)) != len(source_rows):
            raise ValueError("Generation full-split count disagrees with frozen artifact")
        if int(config.get("n_evaluated_examples", -1)) != len(expected_ids):
            raise ValueError("Generation evaluated-example count is inconsistent")
    generation_catalog_matcher = CatalogMatcher(
        load_catalog(artifact / "catalog.json")
    )
    for row in raw:
        example_id = str(row.get("id", ""))
        if example_id not in source_rows:
            raise ValueError(f"Prediction ID is absent from artifact split: {example_id!r}")
        source = source_rows[example_id]
        if str(row.get("ground_truth", "")) != str(source.get("chosen", "")):
            raise ValueError(f"{example_id}: ground_truth differs from frozen artifact")
        if list(row.get("candidates", [])) != list(source.get("candidates", [])):
            raise ValueError(f"{example_id}: candidate slate differs from frozen artifact")
        if not row.get("user_id"):
            row["user_id"] = source.get("user_id", example_id)
        elif str(row["user_id"]) != (str(source.get("user_id", "")).strip() or example_id):
            raise ValueError(f"{example_id}: user_id differs from frozen artifact")
        if str(row.get("decode_mode", "")) != str(config.get("decode_mode", "")):
            raise ValueError(f"{example_id}: row decode_mode disagrees with generation config")
        if row.get("decode_protocol") and str(row["decode_protocol"]) != protocol:
            raise ValueError(f"{example_id}: row decode_protocol disagrees with config")
        beams = list(row.get("beams", []))
        if len(beams) != configured_returns:
            raise ValueError(
                f"{example_id}: expected exactly {configured_returns} outputs, found {len(beams)}"
            )
        index_key = (
            "sample_index"
            if protocol.startswith(("nucleus_sample", "ancestral_sample"))
            else "rank"
        )
        present_indices = [beam.get(index_key) for beam in beams]
        expected_indices = list(range(1, configured_returns + 1))
        requires_indices = int(config.get("metric_schema_version", 0) or 0) >= 3
        if (requires_indices or any(value is not None for value in present_indices)) and (
            present_indices != expected_indices
        ):
            raise ValueError(f"{example_id}: invalid {index_key} ordering")
        row["decode_protocol"] = protocol
    ids = [str(row.get("id", "")).strip() for row in raw]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Prediction IDs are empty or duplicated")
    if artifact is not None and ids != expected_ids:
        raise ValueError("Prediction IDs/order do not exactly match the configured artifact slice")

    rows = [
        evaluate_row(
            row,
            matcher,
            top_k,
            decisions,
            generation_catalog_matcher,
        )
        for row in raw
    ]
    metric_names = metric_names_for_protocol(protocol, rows)
    metrics, bootstrap = summarize_metrics(
        rows,
        metric_names,
        cluster_key="user_id",
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        bootstrap_batch_size=args.bootstrap_batch_size,
        ratio_metrics={
            "trajectory_support_loss_per_prefix_micro": (
                "trajectory_support_loss_sum",
                "support_prefix_count",
            ),
            "support_mass_mean_micro": (
                "support_mass_sum",
                "support_prefix_count",
            ),
            "support_hazard_mean_micro": (
                "support_hazard_sum",
                "support_prefix_count",
            ),
        },
    )

    all_exit_positions = [
        int(beam["exit_position"]) + 1
        for row in raw
        for beam in list(row.get("beams", []))[:top_k]
        if beam.get("exit_position") is not None
    ]
    total_trajectories = len(raw) * top_k
    evaluated_unmatched_keys = {
        canonicalize_title(beam.get("text", ""))
        for row in raw
        for beam in list(row.get("beams", []))[:top_k]
        if not matcher.canonical_contains(beam.get("text", ""))
    }
    used_decision_keys = evaluated_unmatched_keys & set(decisions)
    used_decision_status_counts = Counter(
        decisions[key].entity_status for key in used_decision_keys
    )
    catalog_scope = (
        catalog_scope_from_manifest({"catalog_scope": args.catalog_scope})
        if catalog_mismatch
        else catalog_scope_from_manifest(manifest)
    )
    catalog_definition = (
        f"external evaluation catalog explicitly labeled {catalog_scope!r}"
        if catalog_mismatch
        else manifest.get("catalog_definition")
    )
    summary: Dict[str, Any] = {
        "metric_schema_version": 3,
        "result_family": "free_generation",
        "protocol": protocol,
        "seed": args.seed,
        "evaluation_seed": args.seed,
        "generation_seed": generation_seed,
        "training_seed": training_seed,
        "experimental_training_signature_sha256": (
            experimental_training_signature_sha256
        ),
        "binding_strength": binding_strength,
        **training_identity_fields,
        "policy_adapter_sha256": policy_adapter_sha256,
        "n_examples": len(rows),
        "n_full_split_examples": int(config.get("n_full_split_examples", len(rows))),
        "n_evaluated_examples": int(config.get("n_evaluated_examples", len(rows))),
        "evaluated_ids_sha256": config.get("evaluated_ids_sha256"),
        "formal_evaluation_eligible": bool(
            config.get("formal_evaluation_eligible", False)
            and not args.allow_incomplete
        ),
        "n_generated_outputs": total_trajectories,
        "catalog_size": len(matcher.titles),
        "catalog_scope": catalog_scope,
        "catalog_definition": catalog_definition,
        "catalog_path": str(catalog_path),
        "catalog_sha256": catalog_hash,
        "generation_catalog_sha256": generated_catalog_hash or None,
        "catalog_hash_verified": bool(generated_catalog_hash == catalog_hash),
        "predictions_sha256": predictions_hash,
        "generation_predictions_sha256": configured_predictions_hash or None,
        "generation_config_sha256": generation_config_sha256,
        "predictions_hash_verified": predictions_hash_verified,
        "split_hash_verified": split_hash_verified,
        "manifest_hash_verified": manifest_hash_verified,
        "artifact_dir": str(artifact) if artifact else None,
        "dataset": manifest.get("dataset"),
        "split": config.get("split"),
        "model_name": config.get("model_name"),
        "model_name_resolved_or_identifier": config.get(
            "model_name_resolved_or_identifier"
        ),
        "adapter_path": config.get("adapter_path"),
        "policy_adapter_provenance": policy_adapter_provenance,
        "policy_training_run_provenance": policy_training_provenance,
        "policy_training_compatibility": config.get(
            "policy_training_compatibility"
        ),
        "base_model_provenance": config.get("base_model_provenance"),
        "split_sha256": config.get("split_sha256"),
        "manifest_sha256": config.get("manifest_sha256"),
        "decoding_parameters": {
            "decode_mode": config.get("decode_mode"),
            "num_beams": int(config.get("num_beams", 0)),
            "num_return_sequences": int(config.get("num_return_sequences", 0)),
            "temperature": (
                float(config.get("temperature"))
                if config.get("decode_mode") == "sample"
                else None
            ),
            "top_p": (
                float(config.get("top_p"))
                if config.get("decode_mode") == "sample"
                else None
            ),
            "top_k": (
                int(config.get("top_k"))
                if config.get("decode_mode") == "sample"
                and config.get("top_k") is not None
                else None
            ),
            "ancestral_sampling": bool(config.get("ancestral_sampling", False)),
            "generation_return_batch_size": int(
                config.get("generation_return_batch_size", 0) or 0
            ),
            "max_new_tokens": int(config.get("max_new_tokens", 0) or 0),
            "max_prompt_length": int(config.get("max_prompt_length", 0) or 0),
            "load_in_4bit": config.get("load_in_4bit"),
            "diagnostic_micro_batch_size": int(
                config.get("diagnostic_micro_batch_size", 1) or 1
            ),
        },
        "generation_library_versions": config.get("library_versions"),
        "mechanism_diagnostic_basis": (
            "trie exit and support metrics always use the frozen generation catalog"
        ),
        "input_integrity": {
            "prediction_ids_labels_slates_match_artifact": True,
            "prediction_order_matches_artifact_slice": True,
            "exact_output_count_per_example": True,
            "decode_mode_and_protocol_consistent": True,
            "prediction_hash_verified": predictions_hash_verified,
            "all_training_artifact_content_hashes_stable": (
                True if initial_training_artifact_hashes is not None else None
            ),
            "legacy_generation_config_without_prediction_hash": (
                configured_predictions_hash == ""
            ),
        },
        "matching_protocols": {
            "strict": "strip surrounding whitespace, then case-sensitive exact full-string equality",
            "canonical": "Unicode NFKC, casefold, collapse whitespace, strip; no fuzzy classification",
            "adjudicated": (
                "manual entity/format labels for canonical-unmatched unique outputs; "
                "fuzzy suggestions are review aids only"
            ),
        },
        "ranking_metrics_emitted": False,
        "ranking_note": (
            "HR/NDCG/MRR are intentionally absent. Use scripts.evaluate_ranking "
            "for candidate policy ranking."
        ),
        "metrics": metrics,
        "bootstrap": bootstrap,
        "adjudication": {
            "input_path": str(adjudications_path) if adjudications_path else None,
            "input_sha256": adjudications_sha256,
            "n_loaded_unique_decisions": len(decisions),
            "n_used_unique_decisions": len(used_decision_keys),
            "n_unused_unique_decisions": len(set(decisions) - used_decision_keys),
            "used_entity_status_counts": dict(sorted(used_decision_status_counts.items())),
            "fully_entity_resolved": "entity_catalog_ood_rate" in metrics,
            "fully_format_resolved": "format_invalid_rate" in metrics,
        },
        "first_exit": {
            "position_indexing": "one-based generated-token position",
            "n_trajectories": total_trajectories,
            "n_exits": len(all_exit_positions),
            "mean_position_conditional_on_exit": (
                mean(all_exit_positions) if all_exit_positions else None
            ),
            "within_first_1_over_all_trajectories": (
                sum(position <= 1 for position in all_exit_positions) / total_trajectories
            ),
            "within_first_2_over_all_trajectories": (
                sum(position <= 2 for position in all_exit_positions) / total_trajectories
            ),
        },
        "canonical_catalog_collisions": len(matcher.canonical_collisions),
        "deprecated_aliases_not_emitted": {
            "ooc1": "strict_catalog_violation_top1",
            "valid1": "1 - strict_catalog_violation_top1",
            "beam_invalid_fraction": "strict_catalog_violation_rate",
            "support_mass_top1": "support_mass_mean_top1",
            "support_mass_mean": "support_mass_mean_macro",
            "support_hazard_top1": "support_hazard_max_top1",
            "support_hazard_mean": "support_hazard_max_macro",
        },
    }

    decoding_signature = json.dumps(
        {
            "decoding_parameters": summary["decoding_parameters"],
            "generation_library_versions": summary["generation_library_versions"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    resolved_model_identifier = str(
        config.get("model_name_resolved_or_identifier", config.get("model_name", ""))
    )
    for row in rows:
        row.update(
            {
                "result_family": "free_generation",
                "dataset": str(manifest.get("dataset", "")),
                "split": str(config.get("split", "")),
                "catalog_scope": catalog_scope,
                "catalog_sha256": catalog_hash,
                "generation_catalog_sha256": generated_catalog_hash,
                "split_sha256": str(config.get("split_sha256", "")),
                "evaluation_seed": args.seed,
                "generation_seed": generation_seed,
                "training_seed": training_seed,
                "experimental_training_signature_sha256": (
                    experimental_training_signature_sha256
                ),
                "binding_strength": binding_strength,
                **training_identity_fields,
                "evaluated_ids_sha256": config.get("evaluated_ids_sha256"),
                "n_full_split_examples": config.get("n_full_split_examples"),
                "n_evaluated_examples": config.get("n_evaluated_examples"),
                "formal_evaluation_eligible": bool(
                    config.get("formal_evaluation_eligible", False)
                    and not args.allow_incomplete
                ),
                "policy_adapter_sha256": policy_adapter_sha256,
                "policy_training_run_sha256": (
                    policy_training_provenance.get("sha256")
                    if isinstance(policy_training_provenance, dict)
                    else None
                ),
                "policy_manifest_sha256": (
                    policy_training_provenance.get("policy_manifest_sha256")
                    if isinstance(policy_training_provenance, dict)
                    else None
                ),
                "base_model_identity_sha256": (
                    config.get("base_model_provenance", {}).get("identity_sha256")
                    if isinstance(config.get("base_model_provenance"), dict)
                    else None
                ),
                "model_name": resolved_model_identifier,
                "decoding_signature": decoding_signature,
            }
        )

    _write_csv(output_dir / "per_example.csv", rows)
    review = build_review_queue(
        raw, top_k, matcher, decisions, args.max_review_suggestions
    )
    _write_csv(output_dir / "unmatched_review.csv", review, REVIEW_FIELDS)
    unmatched_occurrences = sum(int(row["occurrence_count"]) for row in review)
    resolved_unmatched_occurrences = sum(
        int(row["occurrence_count"])
        for row in review
        if row["entity_status"] not in {"", "ambiguous"}
    )
    summary["adjudication"]["n_unique_canonical_unmatched"] = len(review)
    summary["adjudication"]["n_canonical_unmatched_occurrences"] = unmatched_occurrences
    summary["adjudication"]["resolved_unmatched_occurrences"] = resolved_unmatched_occurrences
    summary["adjudication"]["unmatched_occurrence_coverage"] = (
        resolved_unmatched_occurrences / unmatched_occurrences
        if unmatched_occurrences
        else 1.0
    )
    summary["adjudication"]["review_queue"] = str(output_dir / "unmatched_review.csv")
    if sha256_file(predictions) != predictions_hash:
        raise RuntimeError("Predictions file changed during evaluation")
    if config_path.is_file() and sha256_file(config_path) != generation_config_sha256:
        raise RuntimeError("Generation completion config changed during evaluation")
    if sha256_file(catalog_path) != catalog_hash:
        raise RuntimeError("Evaluation catalog changed during evaluation")
    if initial_training_artifact_hashes is not None:
        _, final_training_artifact_hashes = validate_training_artifact_manifest(
            artifact
        )
        if final_training_artifact_hashes != initial_training_artifact_hashes:
            raise RuntimeError(
                "Frozen train/validation/test/catalog files changed during evaluation"
            )
    if (
        adjudications_path is not None
        and sha256_file(adjudications_path) != adjudications_sha256
    ):
        raise RuntimeError("Adjudication file changed during evaluation")
    summary["output_integrity"] = {
        "per_example_csv_sha256": sha256_file(output_dir / "per_example.csv"),
        "unmatched_review_csv_sha256": sha256_file(
            output_dir / "unmatched_review.csv"
        ),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_temporary = output_dir / "metrics.json.in_progress"
    metrics_temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics_temporary.replace(metrics_path)
    status_path.write_text(
        json.dumps(
            {
                "metric_schema_version": 3,
                "completed": True,
                "status": "completed",
                "metrics_json_sha256": sha256_file(metrics_path),
                "predictions_sha256": predictions_hash,
                "protocol": protocol,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
