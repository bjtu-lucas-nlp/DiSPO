#!/usr/bin/env python3
"""Materialize legacy noise-ratio or clean splits for the shared harness.

The legacy datasets mix JSON arrays and JSONL files with a ``.json`` suffix
and do not ship a common item vocabulary.  This entry point handles both file
formats and freezes an observed catalog from every split when no authoritative
catalog is supplied.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from dehallucination_sdpo.data import (
    PromptRenderer,
    load_catalog,
    materialize_split,
    normalize_history,
    normalize_items,
    sha256_file,
    write_jsonl,
)


LEGACY_DATASETS = {
    "movielens": {
        "clean_train": "movielens/ml-latest-small-processed/noize_ratio/clean_train.json",
        "clean_validation": "movielens/ml-latest-small-processed/noize_ratio/clean_vali.json",
        "noise_train": "movielens/ml-latest-small-processed/noize_ratio/full_noise_train.json",
        "noise_validation": "movielens/ml-latest-small-processed/noize_ratio/full_noise_vali.json",
        "clean_test": "movielens/ml-latest-small-processed/noize_ratio/clean_test.json",
        "noise_test": "movielens/ml-latest-small-processed/noize_ratio/full_noise_test.json",
    },
    "yelp": {
        "clean_train": "yelp/yelp_dataset_processed/clean_train.json",
        "clean_validation": "yelp/yelp_dataset_processed/clean_vali.json",
        "noise_train": "yelp/yelp_dataset_processed/train.json",
        "noise_validation": "yelp/yelp_dataset_processed/vali.json",
        "clean_test": "yelp/yelp_dataset_processed/clean_test.json",
        "noise_test": "yelp/yelp_dataset_processed/test.json",
    },
    "amazon_book": {
        "clean_train": "amazon/book_processed/clean_train.json",
        "clean_validation": "amazon/book_processed/clean_vali.json",
        "noise_train": "amazon/book_processed/train.json",
        "noise_validation": "amazon/book_processed/vali.json",
        "clean_test": "amazon/book_processed/clean_test.json",
        "noise_test": "amazon/book_processed/test.json",
    },
    "amazon_movie": {
        "clean_train": "amazon/movie_processed/clean_train.json",
        "clean_validation": "amazon/movie_processed/clean_vali.json",
        "noise_train": "amazon/movie_processed/train.json",
        "noise_validation": "amazon/movie_processed/vali.json",
        "clean_test": "amazon/movie_processed/clean_test.json",
        "noise_test": "amazon/movie_processed/test.json",
    },
    "amazon_cd": {
        "clean_train": "amazon/cd_processed/clean_train.json",
        "clean_validation": "amazon/cd_processed/clean_vali.json",
        "noise_train": "amazon/cd_processed/train.json",
        "noise_validation": "amazon/cd_processed/vali.json",
        "clean_test": "amazon/cd_processed/clean_test.json",
        "noise_test": "amazon/cd_processed/test.json",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(LEGACY_DATASETS), required=True)
    parser.add_argument("--legacy_data_root", required=True)
    parser.add_argument("--prompt_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--catalog_path",
        default="",
        help="Optional authoritative JSON/TXT catalog. By default, freeze the union of observed titles.",
    )
    parser.add_argument("--max_negatives", type=int, default=19)
    parser.add_argument(
        "--noise_ratio",
        type=int,
        choices=[0, 1],
        default=1,
        help="Legacy switch: 1 uses full-noise train/validation; 0 uses clean.",
    )
    parser.add_argument(
        "--test_protocol",
        choices=["clean", "noise_matched"],
        default="clean",
        help="Published legacy inference uses clean test even when noise_ratio=1.",
    )
    parser.add_argument("--seed", type=int, default=1958)
    return parser.parse_args()


def read_legacy_records(path: Path) -> List[Dict[str, Any]]:
    """Read either a JSON list or JSONL, regardless of filename suffix."""
    raw = path.read_text(encoding="utf-8")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        rows: List[Dict[str, Any]] = []
        for line_number, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSONL") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
        return rows
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{path} must contain a JSON list of objects or JSONL objects")
    return value


def observed_catalog(raw_splits: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """Approximate the legacy catalog with all titles observed in the frozen data."""
    titles = set()
    for rows in raw_splits.values():
        for row in rows:
            titles.update(normalize_history(row.get("historyList")))
            titles.update(normalize_items(row.get("itemList")))
            chosen = str(row.get("trueSelection", "")).strip()
            if chosen:
                titles.add(chosen)
    return sorted(title for title in titles if title)


def main() -> None:
    args = parse_args()
    if args.max_negatives <= 0:
        raise ValueError("max_negatives must be positive")
    root = Path(args.legacy_data_root).expanduser().resolve()
    dataset_paths = LEGACY_DATASETS[args.dataset]
    train_prefix = "noise" if args.noise_ratio == 1 else "clean"
    test_prefix = "noise" if args.test_protocol == "noise_matched" else "clean"
    paths = {
        "train": root / dataset_paths[f"{train_prefix}_train"],
        "validation": root / dataset_paths[f"{train_prefix}_validation"],
        "test": root / dataset_paths[f"{test_prefix}_test"],
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing legacy split files: {missing}")

    raw_splits = {split: read_legacy_records(path) for split, path in paths.items()}
    if args.catalog_path:
        catalog_source = Path(args.catalog_path).expanduser().resolve()
        catalog = load_catalog(catalog_source)
        catalog_scope = "authoritative"
        catalog_definition = "authoritative catalog supplied by --catalog_path"
    else:
        catalog_source = None
        catalog = observed_catalog(raw_splits)
        catalog_scope = "observed_union"
        catalog_definition = (
            "observed-title union over historyList, itemList, and trueSelection in the "
            "selected train/validation/test protocol; catalog membership metadata only"
        )

    catalog_set = set(catalog)
    renderer = PromptRenderer(args.prompt_path, seed=args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    candidate_sizes: Dict[str, List[int]] = {}
    for split, raw_rows in raw_splits.items():
        rows = materialize_split(raw_rows, split, renderer, args.max_negatives, args.seed)
        missing_titles = sorted(
            {item for row in rows for item in row["candidates"] if item not in catalog_set}
        )
        if missing_titles:
            raise ValueError(
                f"{split}: {len(missing_titles)} candidate titles missing from catalog; "
                f"first={missing_titles[:3]}"
            )
        write_jsonl(rows, output_dir / f"{split}.jsonl")
        counts[split] = len(rows)
        candidate_sizes[split] = sorted({len(row["candidates"]) for row in rows})

    catalog_output = output_dir / "catalog.json"
    catalog_output.write_text(
        json.dumps({"titles": catalog}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "dataset": args.dataset,
        "protocol": "legacy_noise_ratio_protocol",
        "noise_ratio": args.noise_ratio,
        "test_protocol": args.test_protocol,
        "source_files": {split: str(path) for split, path in paths.items()},
        "source_sha256": {split: sha256_file(path) for split, path in paths.items()},
        "prompt_path": str(Path(args.prompt_path).expanduser().resolve()),
        "prompt_sha256": sha256_file(args.prompt_path),
        "catalog_scope": catalog_scope,
        "catalog_definition": catalog_definition,
        "catalog_source": str(catalog_source) if catalog_source else None,
        "catalog_source_sha256": sha256_file(catalog_source) if catalog_source else None,
        "catalog_size": len(catalog),
        "max_negatives": args.max_negatives,
        "seed": args.seed,
        "split_counts": counts,
        "candidate_sizes": candidate_sizes,
        "artifact_sha256": {
            split: sha256_file(output_dir / f"{split}.jsonl")
            for split in ("train", "validation", "test")
        },
    }
    manifest["artifact_sha256"]["catalog"] = sha256_file(catalog_output)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
