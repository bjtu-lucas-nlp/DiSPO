#!/usr/bin/env python3
"""Measure two-annotator agreement for canonical-unmatched generations."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Dict, List, Mapping

from dehallucination_sdpo.evaluation import (
    ENTITY_STATUSES,
    FORMAT_STATUSES,
    canonicalize_title,
)


def read_labels(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or [])
    required = {"canonical_text", "entity_status", "format_status"}
    missing = required - fieldnames
    if missing:
        raise ValueError(f"{path}: empty or missing columns {sorted(missing)}")
    output = {}
    for line, row in enumerate(rows, 2):
        entity = str(row.get("entity_status", "")).strip()
        if not entity:
            continue
        if entity not in ENTITY_STATUSES:
            raise ValueError(f"{path}:{line}: invalid entity_status {entity!r}")
        format_status = str(row.get("format_status", "")).strip()
        if format_status not in FORMAT_STATUSES:
            raise ValueError(f"{path}:{line}: invalid format_status {format_status!r}")
        key = canonicalize_title(row.get("canonical_text", ""))
        if key in output:
            raise ValueError(f"{path}:{line}: duplicate canonical_text {key!r}")
        output[key] = dict(row)
    return output


def cohen_kappa(left: List[str], right: List[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    labels = set(left_counts) | set(right_counts)
    expected = sum(
        (left_counts[label] / len(left)) * (right_counts[label] / len(right))
        for label in labels
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--annotator_a", required=True)
    parser.add_argument("--annotator_b", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--conflicts_csv", required=True)
    args = parser.parse_args()
    left = read_labels(Path(args.annotator_a).expanduser().resolve())
    right = read_labels(Path(args.annotator_b).expanduser().resolve())
    if set(left) != set(right):
        raise ValueError(
            "Annotators must label the same canonical outputs; "
            f"only_a={sorted(set(left) - set(right))[:3]}, "
            f"only_b={sorted(set(right) - set(left))[:3]}"
        )
    keys = sorted(left)
    entity_a = [left[key]["entity_status"].strip() for key in keys]
    entity_b = [right[key]["entity_status"].strip() for key in keys]
    format_a = [left[key].get("format_status", "").strip() for key in keys]
    format_b = [right[key].get("format_status", "").strip() for key in keys]
    conflicts = []
    for key, a_entity, b_entity, a_format, b_format in zip(
        keys, entity_a, entity_b, format_a, format_b
    ):
        if a_entity != b_entity or a_format != b_format:
            conflicts.append(
                {
                    "canonical_text": key,
                    "annotator_a_entity_status": a_entity,
                    "annotator_b_entity_status": b_entity,
                    "annotator_a_format_status": a_format,
                    "annotator_b_format_status": b_format,
                    "consensus_entity_status": "",
                    "consensus_matched_catalog_title": "",
                    "consensus_format_status": "",
                    "adjudicator_notes": "",
                }
            )
    payload = {
        "n_double_annotated_unique_outputs": len(keys),
        "entity_exact_agreement": (
            sum(a == b for a, b in zip(entity_a, entity_b)) / len(keys) if keys else None
        ),
        "entity_cohen_kappa": cohen_kappa(entity_a, entity_b),
        "format_exact_agreement": (
            sum(a == b for a, b in zip(format_a, format_b)) / len(keys) if keys else None
        ),
        "format_cohen_kappa": cohen_kappa(format_a, format_b),
        "n_conflicts": len(conflicts),
    }
    output_json = Path(args.output_json).expanduser().resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    conflict_path = Path(args.conflicts_csv).expanduser().resolve()
    conflict_path.parent.mkdir(parents=True, exist_ok=True)
    if conflicts:
        with conflict_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(conflicts[0]))
            writer.writeheader()
            writer.writerows(conflicts)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
