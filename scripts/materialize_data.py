#!/usr/bin/env python3
"""Freeze prompts, nested negative banks, splits, catalog, and hashes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dehallucination_sdpo.data import (
    PromptRenderer,
    load_catalog,
    materialize_split,
    read_records,
    resolve_dataset_dir,
    sha256_file,
    split_path,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", default="movielens_new")
    parser.add_argument("--new_data_root", required=True)
    parser.add_argument("--data_dir", default="")
    parser.add_argument("--prompt_path", required=True)
    parser.add_argument("--catalog_path", default="", help="Defaults to DATA_DIR/item_vocab.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_negatives", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1958)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_negatives <= 0:
        raise ValueError("max_negatives must be positive")
    directory = resolve_dataset_dir(args.dataset, args.new_data_root, args.data_dir)
    paths = {split: split_path(directory, split) for split in ["train", "validation", "test"]}
    catalog_path = Path(args.catalog_path).expanduser().resolve() if args.catalog_path else directory / "item_vocab.json"
    catalog = load_catalog(catalog_path)
    catalog_set = set(catalog)
    renderer = PromptRenderer(args.prompt_path, seed=args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    candidate_sizes = {}
    for split, source in paths.items():
        raw = read_records(source)
        rows = materialize_split(raw, split, renderer, args.max_negatives, args.seed)
        missing = sorted({item for row in rows for item in row["candidates"] if item not in catalog_set})
        if missing:
            raise ValueError(f"{split}: {len(missing)} candidate titles missing from catalog; first={missing[:3]}")
        target = output_dir / f"{split}.jsonl"
        write_jsonl(rows, target)
        counts[split] = len(rows)
        candidate_sizes[split] = sorted({len(row["candidates"]) for row in rows})
    catalog_output = output_dir / "catalog.json"
    catalog_output.write_text(
        json.dumps({"titles": catalog}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "dataset": args.dataset,
        "catalog_scope": "authoritative",
        "catalog_definition": (
            "authoritative item vocabulary supplied by --catalog_path or "
            "DATA_DIR/item_vocab.json"
        ),
        "source_directory": str(directory),
        "prompt_path": str(Path(args.prompt_path).expanduser().resolve()),
        "prompt_sha256": sha256_file(args.prompt_path),
        "catalog_source": str(catalog_path),
        "catalog_source_sha256": sha256_file(catalog_path),
        "catalog_size": len(catalog),
        "title_normalization": "strip surrounding whitespace once during materialization",
        "max_negatives": args.max_negatives,
        "seed": args.seed,
        "split_counts": counts,
        "candidate_sizes": candidate_sizes,
        "source_sha256": {split: sha256_file(path) for split, path in paths.items()},
        "artifact_sha256": {
            split: sha256_file(output_dir / f"{split}.jsonl")
            for split in ["train", "validation", "test"]
        },
    }
    manifest["artifact_sha256"]["catalog"] = sha256_file(catalog_output)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
