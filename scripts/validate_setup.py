#!/usr/bin/env python3
"""Fail-fast checks before scheduling expensive experiments."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

from dehallucination_sdpo.data import load_catalog, read_records, sha256_file
from dehallucination_sdpo.models import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--sft_adapter", default="")
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--max_response_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()
    paths = {
        "model": Path(args.model_name).expanduser().resolve(),
        "artifact_dir": Path(args.artifact_dir).expanduser().resolve(),
    }
    if args.sft_adapter:
        paths["sft_adapter"] = Path(args.sft_adapter).expanduser().resolve()
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{label}: {path}")
    versions = {}
    for package in ["transformers", "datasets", "peft", "accelerate", "bitsandbytes"]:
        module = importlib.import_module(package)
        versions[package] = getattr(module, "__version__", "unknown")
    artifact = paths["artifact_dir"]
    manifest_path = artifact / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = {split: read_records(artifact / f"{split}.jsonl") for split in ["train", "validation", "test"]}
    ids = [row["id"] for split in rows.values() for row in split]
    if len(ids) != len(set(ids)):
        raise ValueError("IDs collide across splits")
    catalog = set(load_catalog(artifact / "catalog.json"))
    missing = {row["chosen"] for split in rows.values() for row in split if row["chosen"] not in catalog}
    if missing:
        raise ValueError(f"Chosen titles missing from catalog: {sorted(missing)[:3]}")
    for split, split_rows in rows.items():
        for row in split_rows:
            if not row["prompt"].endswith(" ") or row["prompt"].endswith("  "):
                raise ValueError(f"{row['id']}: prompt must end in exactly one space")
            candidates = row["candidates"]
            if row["chosen"] not in candidates or len(candidates) != len(set(candidates)):
                raise ValueError(f"{row['id']}: invalid chosen/candidate slate")
            if split != "test" and not row.get("negative_pool"):
                raise ValueError(f"{row['id']}: missing negative_pool")
    recorded_hashes = manifest.get("artifact_sha256", {})
    for split in ("train", "validation", "test"):
        actual = sha256_file(artifact / f"{split}.jsonl")
        if recorded_hashes.get(split) != actual:
            raise ValueError(f"{split} artifact hash differs from manifest")
    if recorded_hashes.get("catalog") != sha256_file(artifact / "catalog.json"):
        raise ValueError("catalog artifact hash differs from manifest")

    tokenizer = load_tokenizer(args.model_name)
    title_lengths = [
        (
            max(
                len(tokenizer(title, add_special_tokens=False)["input_ids"]),
                len(tokenizer(" " + title, add_special_tokens=False)["input_ids"]),
            ) + 1,
            title,
        )
        for title in catalog
    ]
    longest_tokens, longest_title = max(title_lengths)
    if longest_tokens > args.max_response_length:
        raise ValueError(
            f"Catalog title needs {longest_tokens} tokens including EOS, exceeding "
            f"max_response_length={args.max_response_length}: {longest_title!r}"
        )
    if longest_tokens > args.max_new_tokens:
        raise ValueError(
            f"Catalog title needs {longest_tokens} tokens including EOS, exceeding "
            f"max_new_tokens={args.max_new_tokens}: {longest_title!r}"
        )
    payload = {
        "versions": versions,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "paths": {key: str(value) for key, value in paths.items()},
        "split_sizes": {split: len(value) for split, value in rows.items()},
        "catalog_size": len(catalog),
        "manifest_protocol": manifest.get("protocol", "rebuilt"),
        "manifest_noise_ratio": manifest.get("noise_ratio"),
        "manifest_test_protocol": manifest.get("test_protocol"),
        "manifest_max_negatives": manifest.get("max_negatives"),
        "max_catalog_title_tokens_including_eos": longest_tokens,
        "status": "OK",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
