"""Separate endpoint failures, checkpoint-time evidence, and log proxies."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .evidence import (EvidenceError, discover, load_metrics, check_compatible,
                       read_candidate_mass, source_record, sha256_file)
from .statistics import cluster_mean
from .training import read_training, series

METHODS = ["sft", "continued_sft", "dpo_k1", "sdpo_k3"]
LABELS = {"sft": "SFT", "continued_sft": "Cont. SFT", "dpo_k1": "DPO (K=1)", "sdpo_k3": "S-DPO (K=3)"}


def metric(m, key):
    value = (m or {}).get("metrics", {}).get(key)
    if not isinstance(value, dict) or not math.isfinite(float(value.get("mean", float("nan")))):
        raise EvidenceError(f"Missing measured metric: {key}")
    if not 0 <= value["mean"] <= 1:
        raise EvidenceError(f"Fraction outside [0,1]: {key}")
    return value


def complement(stat):
    return {**stat, "mean": 1 - stat["mean"],
            "ci95_low": 1 - stat["ci95_high"] if stat.get("ci95_high") is not None else None,
            "ci95_high": 1 - stat["ci95_low"] if stat.get("ci95_low") is not None else None}


def _requested(m, args, *, initialization=False):
    if m.get("dataset") != args.dataset or m.get("split") != args.split:
        raise EvidenceError("Requested dataset/split disagrees with metrics")
    evaluation_seed = m.get("evaluation_seed", m.get("seed"))
    if evaluation_seed != args.seed:
        raise EvidenceError("Evaluation seed differs from the figure's requested seed")
    if not initialization and m.get("training_seed") != args.seed:
        raise EvidenceError("Training seed differs from the figure's requested seed")
    b = m.get("bootstrap", {})
    if "cluster" not in str(b.get("method", "")).lower() or b.get("cluster_key") != "user_id":
        raise EvidenceError("Figure intervals require documented user-cluster bootstrap")


def _summary(ranking_dir, *, seed, repetitions):
    m = load_metrics(ranking_dir, require_ranking_protocol=True)
    if m is None:
        raise EvidenceError(f"Completed ranking missing: {ranking_dir}")
    rows = read_candidate_mass(ranking_dir)
    if not rows:
        raise EvidenceError(f"Candidate scores missing: {ranking_dir}")
    users = [r["user_id"] for r in rows]
    result = {"accuracy": metric(m, "overall_accuracy")}
    for key, source in [("margin", "reward_min_margin"), ("slate_mass", "z_slate")]:
        values = [r[source] for r in rows]
        result[key] = (cluster_mean(values, users, repetitions=repetitions, seed=seed)
                       if all(v is not None for v in values) else None)
    return result, m


def _generation(directory, mode):
    m = load_metrics(directory)
    if m is None:
        return None, None
    expected = {"greedy": ("free_greedy", 1), "beam10": ("free_beam10", 10),
                "sample10": ("nucleus_sample10", 10)}
    protocol, count = expected[mode]
    d = m.get("decoding_parameters", {})
    if m.get("protocol") != protocol or d.get("num_return_sequences") != count:
        raise EvidenceError(f"Wrong decoding protocol for {mode}: {directory}")
    key = "strict_catalog_violation_top1" if mode == "greedy" else "strict_catalog_violation_rate"
    return metric(m, key), m


def _compatibility(items):
    warnings = check_compatible(items)
    bases = {m.get("base_model_provenance", {}).get("identity_sha256") for m in items if m}
    if len(bases - {None}) > 1:
        raise EvidenceError("Different base-model identities in one figure")
    return warnings


def endpoints(args):
    paths = discover(args.dataset, args.seed, args.eval_root, args.train_root,
                     args.split, args.model, args.registry)
    models, sources, metadata, warnings, pending = {}, [], {}, [], []
    for key in METHODS:
        p = paths[key]
        rank = load_metrics(p["ranking_dir"], require_ranking_protocol=True)
        if rank is None:
            raise EvidenceError(f"Research-problem figure needs {key} ranking")
        row, rank = _summary(p["ranking_dir"], seed=args.seed, repetitions=args.bootstrap_samples)
        metadata[key] = {"ranking": rank}
        row["label"] = LABELS[key]
        for mode in ("greedy", "beam10", "sample10"):
            row[mode], m = _generation(p["generation_dirs"][mode], mode)
            metadata[key][mode] = m
            if m is None:
                pending.append(f"{key}/{mode}")
            else:
                sources.append(source_record(p["generation_dirs"][mode] / "metrics.json"))
        if row["greedy"] is None:
            raise EvidenceError(f"Greedy evaluation required for {key}")
        row["catalog_valid"] = complement(row["greedy"])
        warnings += check_compatible(metadata[key].values(), same_policy=True)
        for name in ("metrics.json", "candidate_scores.jsonl"):
            sources.append(source_record(p["ranking_dir"] / name))
        models[key] = row
    for mode in ("greedy", "beam10", "sample10"):
        warnings += check_compatible([m[mode] for m in metadata.values()], same_decode=True)
    all_meta = [m for group in metadata.values() for m in group.values() if m]
    warnings += _compatibility(all_meta)
    sft_hash = metadata["sft"]["ranking"].get("policy_adapter_sha256")
    betas = set()
    for key in ("dpo_k1", "sdpo_k3"):
        m = metadata[key]["ranking"]
        if not sft_hash or m.get("reference_adapter_provenance", {}).get("content_sha256") != sft_hash:
            raise EvidenceError("Common full-slate margins require the identical SFT reference")
        if models[key]["margin"] is None:
            raise EvidenceError(f"Reference-relative candidate scores missing for {key}")
        betas.add(m.get("reward_diagnostic_protocol", {}).get("beta"))
    if len(betas) != 1 or None in betas:
        raise EvidenceError("DPO and S-DPO reward scales differ or are missing")
    if pending and not args.allow_partial:
        raise EvidenceError("Decoder evaluations pending: " + ", ".join(pending))
    for m in all_meta:
        _requested(m, args)
    sample = next((g["sample10"] for g in metadata.values() if g["sample10"]), None)
    return {"kind": "endpoints", "models": models, "sources": sources, "metadata": metadata,
            "warnings": sorted(set(warnings)), "pending": pending, "dataset": args.dataset,
            "split": args.split, "seed": args.seed, "n_examples": metadata["sft"]["ranking"]["n_examples"],
            "catalog_scope": metadata["sft"]["greedy"].get("catalog_scope"),
            "sample_parameters": (sample or {}).get("decoding_parameters", {})}


def _trajectory_identity(metadata, sft_hash):
    """Policies change over time; references, prompts and evaluation must not."""
    _compatibility([m for group in metadata for m in group.values() if m])
    check_compatible([group["greedy"] for group in metadata], same_decode=True)
    scales = set()
    for group in metadata[1:]:
        rank = group["ranking"]
        if rank.get("reference_adapter_provenance", {}).get("content_sha256") != sft_hash:
            raise EvidenceError("A trajectory point uses a different SFT reference")
        scales.add(rank.get("reward_diagnostic_protocol", {}).get("beta"))
    if len(scales) > 1 or None in scales:
        raise EvidenceError("Reward beta changed within trajectory")


def checkpoints(args):
    if not args.trajectory:
        raise EvidenceError("--mode steps requires --trajectory checkpoint_trajectory.json [...]")
    curves, sources, all_metadata, pending = [], [], [], []
    common_sft = None
    for run_index, manifest_path in enumerate(args.trajectory):
        manifest_path = manifest_path.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or manifest.get("subset") is not False:
            raise EvidenceError("Expected full-validation checkpoint trajectory schema 1")
        settings = manifest.get("settings", {})
        if settings.get("seed") != args.seed or settings.get("split") != args.split or args.split != "validation":
            raise EvidenceError("Trajectory settings disagree with requested seed/full-validation protocol")
        sources.append(source_record(manifest_path))
        points = manifest.get("points", [])
        steps = [p["step"] for p in points]
        if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in steps) or len(set(steps)) != len(steps):
            raise EvidenceError("Trajectory requires unique nonnegative integer optimizer steps")
        measured, groups = [], []
        for point in sorted(points, key=lambda p: p["step"]):
            if point.get("status") != "completed":
                pending.append(f"{manifest_path.parent.name}/step{point['step']}")
                continue
            directory = Path(point["eval_dir"])
            if not directory.is_absolute():
                directory = manifest_path.parent / directory
            status_path = directory / "inference_status.json"
            if not status_path.is_file() or json.loads(status_path.read_text()).get("completed") is not True:
                raise EvidenceError(f"Incomplete checkpoint inference: {directory}")
            ranking = directory / "validation_candidate_ranking"
            stats, rank_meta = _summary(ranking, seed=args.seed, repetitions=args.bootstrap_samples)
            cv, greedy_meta = _generation(directory / "validation_greedy", "greedy")
            if cv is None:
                raise EvidenceError(f"No direct free-generation evaluation: {directory}")
            check_compatible([rank_meta, greedy_meta], same_policy=True)
            for m in (rank_meta, greedy_meta):
                _requested(m, args, initialization=point["step"] == 0)
            if point["step"] > 0 and rank_meta.get("reward_diagnostic_protocol", {}).get("beta") != settings.get("beta"):
                raise EvidenceError("Checkpoint reward scale disagrees with the archived trajectory plan")
            expected_hash = point.get("policy_adapter_sha256") or point.get("adapter_sha256")
            if not expected_hash or expected_hash != rank_meta.get("policy_adapter_sha256"):
                raise EvidenceError(f"Checkpoint weights differ from recorded point: {directory}")
            stats.update(step=point["step"], greedy=cv, policy_adapter_sha256=expected_hash)
            measured.append(stats)
            groups.append({"ranking": rank_meta, "greedy": greedy_meta})
            for path in (status_path, ranking / "metrics.json", ranking / "candidate_scores.jsonl",
                         directory / "validation_greedy/metrics.json"):
                sources.append(source_record(path))
        if len(measured) < 3 or measured[0]["step"] != 0:
            raise EvidenceError("A drift curve needs measured SFT step 0 and at least TWO measured training checkpoints")
        sft_hash = measured[0]["policy_adapter_sha256"]
        if groups[0]["ranking"].get("training_family") != "sft":
            raise EvidenceError("Step zero must be a verified SFT adapter, not an arbitrary reference")
        if any(g["ranking"].get("sft_initialization_adapter_sha256") != sft_hash for g in groups[1:]):
            raise EvidenceError("A checkpoint was not initialized from the measured SFT step zero")
        if common_sft is not None and common_sft != sft_hash:
            raise EvidenceError("Compared runs have different SFT initializations")
        common_sft = sft_hash
        _trajectory_identity(groups, sft_hash)
        # Exact identity, not an imputed measurement: beta*log(pi_ref/pi_ref)=0.
        measured[0]["margin"] = {"mean": 0., "ci95_low": 0., "ci95_high": 0., "source": "reference identity"}
        if any(p["margin"] is None for p in measured[1:]):
            raise EvidenceError("Checkpoint full-slate reward diagnostics missing")
        first = groups[1]["ranking"]
        k = first.get("training_neg_num")
        label = args.labels[run_index] if args.labels else ("DPO (K=1)" if k == 1 else f"S-DPO (K={k})")
        curves.append({"label": label, "points": measured, "metadata": groups, "manifest": manifest,
                       "training_k": k})
        all_metadata += groups
    _compatibility([m for g in all_metadata for m in g.values()])
    scales = {g["ranking"].get("reward_diagnostic_protocol", {}).get("beta")
              for c in curves for g in c["metadata"][1:]}
    if len(scales) != 1 or None in scales:
        raise EvidenceError("Overlaid trajectories use different reward beta scales")
    check_compatible([g["greedy"] for g in all_metadata], same_decode=True)
    if pending and not args.allow_partial:
        raise EvidenceError("Unevaluated planned checkpoints; use --allow_partial for an explicit partial trajectory")
    m = all_metadata[0]["ranking"]
    return {"kind": "steps", "curves": curves, "sources": sources, "pending": pending,
            "dataset": m["dataset"], "split": m["split"], "seed": args.seed, "n_examples": m["n_examples"],
            "catalog_scope": all_metadata[0]["greedy"].get("catalog_scope"), "warnings": []}


def logs(args):
    if not args.run_dirs:
        raise EvidenceError("--mode logs requires --run_dirs DPO_RUN SDPO_RUN")
    curves, sources, warnings = [], [], []
    for index, path in enumerate(args.run_dirs):
        t = read_training(path)
        if not t["records"]:
            raise EvidenceError(f"No actual structured training log found: {path}")
        c = t["run_config"]
        k = c.get("neg_num")
        if k not in (1, 3) or c.get("seed") != args.seed:
            raise EvidenceError("Log mode needs verified legacy K=1/K=3 run_config with the requested training seed")
        if int(c.get("objective_schema_version", 1)) != 1 or c.get("support_source", "none") != "none":
            raise EvidenceError("Log mode is scoped to plain legacy DPO/S-DPO")
        label = args.labels[index] if args.labels else ("DPO (K=1)" if k == 1 else f"S-DPO (K={k})")
        values = {name: series(t, name, split="eval", x="step") for name in
                  ("rewards/min_margin", "displacement/chosen_ratio", "support/hazard")}
        if not any(len(v) >= 2 for v in values.values()):
            raise EvidenceError(f"Need at least two real validation log points: {path}")
        curves.append({"label": label, "values": values, "run_config": c, "training_k": k})
        warnings += t["warnings"]
        sources.append(source_record(t["source"]))
    return {"kind": "logs", "curves": curves, "sources": sources, "warnings": warnings,
            "pending": [], "dataset": args.dataset, "split": "logged validation",
            "seed": args.seed, "catalog_scope": "teacher-forced proxies, not free-generation risk"}
