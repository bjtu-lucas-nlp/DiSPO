"""Verified experiment readers; no training dependencies or invented data.

Absent files return None. Present but invalid evidence raises EvidenceError.
Mass is calculated from complete EOS-inclusive candidate sequence likelihoods.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


class EvidenceError(ValueError):
    """Evidence cannot support the requested interpretation."""


SCORE = "response_total_logp_including_eos_without_length_normalization"
FIXED_PADDING = "chosen_copy_to_fixed_capacity_discarded_after_forward"
LEGACY = {
    "sft": ("SFT", "sft", "SFT", ""),
    "continued_sft": ("Continued SFT", "continued_sft", "ContinuedSFT", ""),
    "dpo_k1": ("DPO (K=1)", "dpo_k1", "DPO", "_k1"),
    "sdpo_k3": ("S-DPO (K=3)", "sdpo_k3", "SDPO", "_k3"),
    "dehall_legacy": ("DeHall (legacy)", "dehall_sdpo_k3_lambda003", "DeHallSDPO", "_k3_lambda003"),
}
SUFFIXES = {
    "compute_matched": "Base", "lpr_full_slate": "+ LPR",
    "dual_mass_full_slate": "+ Dual mass",
    "lpr_full_slate_dual_mass_full_slate": "+ LPR + Dual mass",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_record(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _existing(paths: Iterable[Path]) -> Path | None:
    return next((p for p in paths if p.is_dir()), None)


def discover(dataset: str, seed: int, eval_root: str | Path,
             train_root: str | Path, split: str = "validation", model: str = "mistral",
             registry: str | Path | Mapping | None = None) -> dict[str, dict[str, Any]]:
    """Resolve conventional paths; optional registry overrides specific paths.

    JSON: {"experiments": {"dpo_k1": {"ranking_dir": "...",
    "generation_dirs": {"greedy": "..."}, "training_dir": "..."}}}.
    The experiments wrapper is optional. Relative overrides are relative to the
    registry file (or cwd for a mapping). Explicit missing paths become None.
    """
    eval_root, train_root = Path(eval_root), Path(train_root)
    identity, seed_name = f"{model}_{dataset}", f"seed{seed}"
    records = {}
    for key, (label, dirname, train_family, suffix) in LEGACY.items():
        old = eval_root / identity / seed_name / dirname
        coherent = eval_root / "PromptSlate20Ranking" / identity / seed_name / dirname
        records[key] = {
            "key": key, "label": label,
            "ranking_dir": _existing([coherent / f"{split}_candidate_ranking", old / f"{split}_candidate_ranking"]),
            "generation_dirs": {mode: _existing([old / f"{split}_{mode}"]) for mode in ("greedy", "beam10", "sample10")},
            "training_dir": _existing([train_root / train_family / identity / f"{seed_name}{suffix}"]),
        }
    for family in ("sdpo", "dehall"):
        eval_family = "V2FullSlateFixedPad20" if family == "sdpo" else "V2FullSlateObservedUnion"
        train_family = "V2FullSlate" if family == "sdpo" else "V2FullSlateObservedUnion"
        for suffix, description in SUFFIXES.items():
            key = f"{family}_v2_{suffix}"
            base = eval_root / eval_family / identity / seed_name / key
            possible = [base / split, base]
            records[key] = {
                "key": key, "label": f"{'S-DPO' if family == 'sdpo' else 'DeHall'} {description}",
                "ranking_dir": _existing([p / f"{split}_candidate_ranking" for p in possible]),
                "generation_dirs": {mode: _existing([p / f"{split}_{mode}" for p in possible]) for mode in ("greedy", "beam10", "sample10")},
                "training_dir": _existing([train_root / train_family / identity / "v2" / key / seed_name]),
            }
    if registry is not None:
        origin = Path.cwd()
        if isinstance(registry, (str, Path)):
            origin, registry = Path(registry).resolve().parent, _read_json(Path(registry))
        for key, override in registry.get("experiments", registry).items():
            if key not in records:
                raise EvidenceError(f"Unknown experiment registry key: {key}")
            for field, value in override.items():
                if field == "label":
                    records[key][field] = str(value)
                elif field in ("ranking_dir", "training_dir"):
                    records[key][field] = _override_path(value, origin)
                elif field == "generation_dirs":
                    for mode, path in value.items():
                        if mode not in ("greedy", "beam10", "sample10"):
                            raise EvidenceError(f"Unknown generation mode: {mode}")
                        records[key][field][mode] = _override_path(path, origin)
                else:
                    raise EvidenceError(f"Unknown registry field: {field}")
    return records


def _override_path(value: str | None, origin: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = origin / path
    return path.resolve() if path.is_dir() else None


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise EvidenceError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"Expected JSON object: {path}")
    return value


def load_metrics(directory: str | Path | None, *, require_ranking_protocol: bool | None = None) -> dict | None:
    """Read full formal metrics and require EOS sum / prompt-slate fixed-pad20.

    Formal eligibility is protocol-specific, NOT authoritative-catalog status.
    """
    if directory is None:
        return None
    path = Path(directory)
    path = path if path.name == "metrics.json" else path / "metrics.json"
    if not path.is_file():
        return None
    metrics = _read_json(path)
    if metrics.get("formal_evaluation_eligible") is not True:
        raise EvidenceError(f"Not a full formal evaluation: {path}")
    count = metrics.get("n_examples")
    if not isinstance(count, int) or count <= 0:
        raise EvidenceError(f"Invalid n_examples: {path}")
    for field in ("n_full_split_examples", "n_evaluated_examples"):
        if field in metrics and metrics[field] != count:
            raise EvidenceError(f"Incomplete split ({field} != n_examples): {path}")
    ranking = metrics.get("result_family") == "candidate_ranking"
    if require_ranking_protocol is True and not ranking:
        raise EvidenceError(f"Expected candidate ranking: {path}")
    if ranking:
        scoring = metrics.get("scoring_parameters", {})
        required = {"score": SCORE, "score_batching": "prompt_slate", "score_batch_size": 20,
                    "score_batch_size_semantics": "maximum_prompt_slate_width", "prompt_slate_padding": FIXED_PADDING}
        for key, value in required.items():
            if scoring.get(key) != value:
                raise EvidenceError(f"Ranking requires {key}={value!r}: {path}")
        if not isinstance(scoring.get("load_in_4bit"), bool):
            raise EvidenceError(f"Ranking precision not recorded: {path}")
    return metrics


def check_compatible(metrics: Iterable[dict | None], *, same_policy: bool = False, same_decode: bool = False) -> list[str]:
    """Reject mismatched data/scoring/catalog and optionally policy/decoder.

    Missing general metadata produce warnings. Catalog/scoring discrepancies
    are errors. Ranking and generation may legitimately differ in result family.
    """
    items, warnings = [m for m in metrics if m is not None], []
    fields = ["dataset", "split", "evaluated_ids_sha256", "split_sha256", "training_artifact_content_sha256", "base_model_identity_sha256"]
    if same_policy:
        fields.append("policy_adapter_sha256")
    for field in fields:
        present = [m[field] for m in items if m.get(field) is not None]
        if len({json.dumps(v, sort_keys=True) for v in present}) > 1:
            raise EvidenceError(f"Incompatible {field}")
        if len(present) != len(items):
            warnings.append(f"Some sources do not record {field}")
    ranking = [m for m in items if m.get("result_family") == "candidate_ranking"]
    for field in ("score", "score_batching", "score_batch_size", "prompt_slate_padding", "cutoff_len", "max_prompt_length", "max_response_length", "load_in_4bit", "library_versions"):
        _same_nested(ranking, "scoring_parameters", field)
    generations = [m for m in items if m.get("result_family") == "free_generation"]
    for field in ("catalog_sha256", "generation_catalog_sha256", "catalog_scope"):
        if len({str(m.get(field)) for m in generations}) > 1:
            raise EvidenceError(f"Incompatible generation {field}")
    if same_decode:
        for field in ("decode_mode", "num_beams", "num_return_sequences", "temperature", "top_p", "top_k", "max_new_tokens", "max_prompt_length", "load_in_4bit"):
            _same_nested(generations, "decoding_parameters", field)
    return warnings


def _same_nested(items: list[dict], parent: str, field: str) -> None:
    if len({json.dumps(m.get(parent, {}).get(field), sort_keys=True) for m in items}) > 1:
        raise EvidenceError(f"Incompatible {parent}.{field}")


def _finite(value: Any, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"Missing/non-numeric {context}") from exc
    if not math.isfinite(result):
        raise EvidenceError(f"Non-finite {context}: {result}")
    return result


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise EvidenceError(f"Invalid JSON at {path}:{number}") from exc
            if not isinstance(row, dict):
                raise EvidenceError(f"Expected row object at {path}:{number}")
            yield row


def _unique_id(row: dict, seen: set, path: Path) -> str:
    value = row.get("id")
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"Missing string example id: {path}")
    if value in seen:
        raise EvidenceError(f"Duplicate example id {value}: {path}")
    seen.add(value)
    return value


def read_candidate_mass(ranking_dir: str | Path | None) -> list[dict] | None:
    """Return exact slate mass and chosen conditional probability per prompt.

    Keys: id, user_id, z_slate, log_z_slate, mass_nll, outside_slate_risk,
    chosen_conditional_mass, chosen_logp, raw_min_margin, reward_min_margin,
    reference_raw_min_margin, ground_truth_rank, slate_size, warnings.
    Missing reference margins remain None. Warnings record tiny positive log-Z
    clamps; log Z > 1e-3 or nonfinite scores are rejected.
    """
    if ranking_dir is None:
        return None
    directory, path = Path(ranking_dir), Path(ranking_dir) / "candidate_scores.jsonl"
    if not path.is_file():
        return None
    metrics = load_metrics(directory, require_ranking_protocol=True)
    if metrics is None:
        raise EvidenceError(f"Mass source is missing metrics.json: {directory}")
    recorded_hash = metrics.get("output_integrity", {}).get("candidate_scores_jsonl_sha256")
    if not recorded_hash or recorded_hash != sha256_file(path):
        raise EvidenceError(f"Candidate scores lack a matching metrics hash: {path}")
    rows, seen, sizes = [], set(), Counter()
    beta = metrics.get("reward_diagnostic_protocol", {}).get("beta")
    for row in _jsonl(path):
        identity = _unique_id(row, seen, path)
        candidates = row.get("candidate_scores")
        if not isinstance(candidates, list) or len(candidates) < 2 or not all(isinstance(c, dict) for c in candidates):
            raise EvidenceError(f"Missing candidate list: {identity}")
        titles = [c.get("title") for c in candidates]
        if any(not isinstance(t, str) or not t for t in titles) or len(set(titles)) != len(titles):
            raise EvidenceError(f"Missing/duplicate candidate titles: {identity}")
        truth = row.get("ground_truth")
        if truth not in titles:
            raise EvidenceError(f"Ground truth absent from slate: {identity}")
        chosen = titles.index(truth)
        for index, candidate in enumerate(candidates):
            if "is_ground_truth" in candidate and candidate["is_ground_truth"] is not (index == chosen):
                raise EvidenceError(f"Inconsistent is_ground_truth: {identity}")
            count = candidate.get("response_token_count_including_eos")
            if count is not None and (not isinstance(count, int) or count < 1):
                raise EvidenceError(f"Invalid EOS-inclusive token count: {identity}")
        scores = [_finite(c.get("policy_logp_sum_including_eos"), f"policy logp {identity}") for c in candidates]
        peak = max(scores)
        raw_log_z = peak + math.log(math.fsum(math.exp(s - peak) for s in scores))
        if raw_log_z > 1e-3:
            raise EvidenceError(f"Slate probability exceeds one (log Z={raw_log_z}): {identity}")
        messages = [f"Tiny positive log Z clamped to zero: {raw_log_z:.9g}"] if raw_log_z > 0 else []
        log_z = min(raw_log_z, 0.0)
        raw_margin = scores[chosen] - max(s for i, s in enumerate(scores) if i != chosen)
        rewards = [c.get("implicit_reward_beta_log_ratio") for c in candidates]
        refs = [c.get("reference_logp_sum_including_eos") for c in candidates]
        reward_margin, ref_margin = None, None
        if any(r is not None for r in rewards) and not all(r is not None for r in rewards):
            raise EvidenceError(f"Partial reference rewards: {identity}")
        if any(r is not None for r in refs) and not all(r is not None for r in refs):
            raise EvidenceError(f"Partial reference scores: {identity}")
        if all(r is not None for r in refs):
            refs = [_finite(r, f"reference score {identity}") for r in refs]
            ref_margin = refs[chosen] - max(r for i, r in enumerate(refs) if i != chosen)
            if beta is not None:
                expected = [_finite(beta, "reference beta") * (p - r) for p, r in zip(scores, refs)]
                if all(r is not None for r in rewards):
                    if any(abs(_finite(r, "reward") - e) > 1e-5 for r, e in zip(rewards, expected)):
                        raise EvidenceError(f"Implicit reward disagrees with reference log ratio: {identity}")
                else:
                    rewards = expected
        if all(r is not None for r in rewards):
            rewards = [_finite(r, f"reward {identity}") for r in rewards]
            reward_margin = rewards[chosen] - max(r for i, r in enumerate(rewards) if i != chosen)
        rank = 1 + sum(s > scores[chosen] for s in scores)
        # Normalize with raw log Z even when its absolute mass needs tiny clamping.
        rows.append({"id": identity, "user_id": row.get("user_id"), "slate_size": len(candidates),
                     "ground_truth": truth, "z_slate": math.exp(log_z), "log_z_slate": log_z,
                     "mass_nll": -log_z, "outside_slate_risk": -math.expm1(log_z),
                     "chosen_conditional_mass": math.exp(scores[chosen] - raw_log_z),
                     "chosen_logp": scores[chosen], "raw_min_margin": raw_margin,
                     "reference_raw_min_margin": ref_margin, "reward_min_margin": reward_margin,
                     "ground_truth_rank": row.get("ground_truth_rank", rank), "warnings": messages})
        sizes[str(len(candidates))] += 1
    if len(rows) != metrics["n_examples"]:
        raise EvidenceError(f"Candidate score count differs from metrics: {path}")
    if metrics.get("candidate_size_distribution") != dict(sizes):
        raise EvidenceError(f"Candidate sizes differ from metrics: {path}")
    return rows


def read_greedy_exits(generation_dir: str | Path | None) -> list[dict] | None:
    """Return ALL greedy examples with zero-based exits or None for no exit.

    CSV positions are 1-based; predictions JSONL positions are 0-based.
    Retain non-exits: the first-exit CDF denominator is ALL prompts.
    """
    if generation_dir is None:
        return None
    directory = Path(generation_dir)
    metrics = load_metrics(directory)
    if metrics is None:
        return None
    if metrics.get("protocol") != "free_greedy":
        raise EvidenceError(f"First-exit panel requires free_greedy: {directory}")
    csv_path, jsonl_path = directory / "per_example.csv", directory / "predictions.jsonl"
    seen, rows = set(), []
    if csv_path.is_file():
        recorded_hash = metrics.get("output_integrity", {}).get("per_example_csv_sha256")
        if recorded_hash and sha256_file(csv_path) != recorded_hash:
            raise EvidenceError(f"Per-example CSV disagrees with metrics hash: {csv_path}")
        indexing = metrics.get("first_exit", {}).get("position_indexing")
        if indexing is not None and indexing != "one-based generated-token position":
            raise EvidenceError(f"Unsupported CSV exit indexing: {indexing}")
        with csv_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if "first_exit_token_position_top1" not in (reader.fieldnames or []):
                raise EvidenceError(f"CSV lacks first-exit positions: {csv_path}")
            for row in reader:
                identity = _unique_id(row, seen, csv_path)
                if "num_outputs" in row and _finite(row["num_outputs"], "num_outputs") != 1:
                    raise EvidenceError(f"Greedy record has multiple outputs: {identity}")
                value = row["first_exit_token_position_top1"]
                position = None if value in ("", "None", "null") else _finite(value, "exit position") - 1
                if position is not None and (position < 0 or position != int(position)):
                    raise EvidenceError(f"Invalid one-based CSV exit: {identity}")
                rows.append({"id": identity, "user_id": row.get("user_id"), "exit_position": int(position) if position is not None else None})
    elif jsonl_path.is_file():
        recorded_hash = metrics.get("predictions_sha256")
        if recorded_hash and sha256_file(jsonl_path) != recorded_hash:
            raise EvidenceError(f"Predictions disagree with metrics hash: {jsonl_path}")
        for row in _jsonl(jsonl_path):
            identity = _unique_id(row, seen, jsonl_path)
            beams = row.get("beams")
            if not isinstance(beams, list) or len(beams) != 1:
                raise EvidenceError(f"Greedy record must contain one beam: {identity}")
            beam = beams[0]
            if "exit_position" not in beam:
                raise EvidenceError(f"Missing trajectory exit diagnostic: {identity}")
            value = beam["exit_position"]
            position = None if value is None else _finite(value, "exit position")
            if position is not None and (position < 0 or position != int(position)):
                raise EvidenceError(f"Invalid zero-based JSON exit: {identity}")
            if "exited" in beam and bool(beam["exited"]) != (position is not None):
                raise EvidenceError(f"Inconsistent exited flag: {identity}")
            rows.append({"id": identity, "user_id": row.get("user_id"), "exit_position": int(position) if position is not None else None})
    else:
        return None
    if len(rows) != metrics["n_examples"]:
        raise EvidenceError(f"Greedy exit count differs from metrics: {directory}")
    recorded_exits = metrics.get("first_exit", {}).get("n_exits")
    if recorded_exits is not None and sum(r["exit_position"] is not None for r in rows) != recorded_exits:
        raise EvidenceError(f"Greedy exit total differs from metrics: {directory}")
    return rows
