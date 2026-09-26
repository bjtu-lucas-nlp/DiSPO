"""Audited evidence for checkpoint-time drift and separate mechanism/sweep panels.

This module never runs training, changes an algorithm, or invents checkpoint data.
"""
from __future__ import annotations

import math
import json
from pathlib import Path

from .build import _calibration, _config, _validate_factorial
from .drift import checkpoints, _generation, _requested, _compatibility, metric
from .evidence import (EvidenceError, discover, load_metrics, read_candidate_mass,
                       check_compatible, source_record)
from .statistics import cluster_mean
from .training import read_training, series
from .dynamics_identity import validate_trajectory_identity, validate_log_identity


STAGES = [
    ("sdpo_v2_compute_matched", "S-DPO"),
    ("dehall_v2_compute_matched", "+ Prefix"),
    ("dehall_v2_dual_mass_full_slate", "Prefix\n+ Mass"),
    ("dehall_v2_lpr_full_slate_dual_mass_full_slate", "+ LPR\n(0.1)"),
]

# Configuration fields that must not silently change within a lambda sweep.
SWEEP_SHARED = (
    "objective_schema_version", "seed", "beta", "neg_num", "rank_neg_num",
    "slate_size", "min_slate_size", "rank_candidate_source", "rank_candidate_order",
    "rank_loss", "rank_temperature", "candidate_forward_mode", "batch_size",
    "eval_batch_size", "gradient_accumulation_steps", "effective_global_batch_size",
    "learning_rate", "num_train_epochs", "warmup_ratio", "weight_decay",
    "cutoff_len", "max_prompt_length", "max_response_length", "load_in_4bit",
    "gradient_checkpointing", "preference_micro_batch_size", "cache_reference_logps",
    "lora_r", "lora_alpha", "lora_dropout", "lambda_nll", "lambda_floor",
    "lambda_sequence_nll", "lambda_support", "support_source", "support_prefix_mode",
    "support_reduction", "support_ooc_only", "max_support_prefixes",
    "support_warmup_steps", "support_catalog_scope", "sample_do_sample",
    "sample_max_new_tokens", "sample_temperature", "sample_top_p",
    "slate_mass_mode", "slate_mass_scope", "slate_mass_budget",
    "slate_mass_budget_rule", "slate_mass_dual_lr", "slate_mass_dual_max",
    "slate_mass_dual_init", "checkpoint_selection", "selected_checkpoint_step",
    "max_steps", "max_train_samples", "max_validation_samples", "optimizer_name",
    "lr_scheduler_type", "max_grad_norm", "effective_adapter_config",
    "support_valid_set", "slate_mass_valid_set",
)


def _batch(c):
    # Never guess world_size from a path or from the optimizer step count.
    value = c.get("effective_global_batch_size")
    return int(value) if value is not None else None


def validate_sweep(configs, lambdas, budget=None):
    if len(configs) != len(lambdas) or not configs:
        raise EvidenceError("Sweep settings and measured runs must correspond one-to-one")
    if len(set(lambdas)) != len(lambdas):
        raise EvidenceError("Duplicate lambda values in one sweep")
    for c, value in zip(configs, lambdas):
        if not c or not math.isclose(float(c.get("lambda_rank", -1)), value, abs_tol=1e-12):
            raise EvidenceError(f"Sweep directory label does not match archived lambda_rank={value}")
        if c.get("rank_loss") != "policy_listnet" or c.get("rank_temperature") != 1:
            raise EvidenceError("This sweep expects full-slate policy ListNet at temperature 1")
        if c.get("slate_mass_mode") != "dual" or c.get("slate_mass_scope") != "current_slate":
            raise EvidenceError("Sweep must retain full-slate Dual Mass")
        if c.get("support_source") != "on_policy" or float(c.get("lambda_support", 0)) <= 0:
            raise EvidenceError("Sweep must retain on-policy Prefix")
        if c.get("neg_num") != 3:
            raise EvidenceError("Sweep expects unchanged S-DPO K=3")
        if any(float(c.get(k, 0)) != 0 for k in ("lambda_nll", "lambda_floor", "lambda_sequence_nll")):
            raise EvidenceError("Unaccounted extra objective in lambda sweep")
        if _batch(c) is None:
            raise EvidenceError("Sweep lacks archived effective global batch size")
        if budget is not None and not math.isclose(float(c.get("slate_mass_budget", -1)), budget,
                                                   rel_tol=1e-6, abs_tol=1e-8):
            raise EvidenceError("Sweep mass budget differs from calibration")
    for field in SWEEP_SHARED:
        if len({json.dumps(c.get(field), sort_keys=True) for c in configs}) > 1:
            raise EvidenceError(f"Lambda sweep also changes {field}; do not pool it as one-factor sweep")
    for field in ("sha256", "scope"):
        if len({c.get("support_catalog_provenance", {}).get(field) for c in configs}) > 1:
            raise EvidenceError(f"Lambda sweep changes support catalog {field}")


def paired_ranking(a, b, *, seed, repetitions):
    """Selected minus comparator; paired by prompt, resampled by user."""
    aa, bb = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    if len(aa) != len(a) or len(bb) != len(b) or aa.keys() != bb.keys():
        raise EvidenceError("Paired sweep comparison requires unique identical prompt IDs")
    ids = sorted(aa)
    if any(aa[i]["user_id"] != bb[i]["user_id"] for i in ids):
        raise EvidenceError("User clusters changed across paired sweep runs")
    result = {}
    transforms = {
        "accuracy": lambda r: float(r == 1),
        "ndcg10": lambda r: 1 / math.log2(r + 1) if r <= 10 else 0.,
        "mrr": lambda r: 1 / r,
    }
    for key, f in transforms.items():
        values = [f(aa[i]["ground_truth_rank"]) - f(bb[i]["ground_truth_rank"]) for i in ids]
        result[key] = cluster_mean(values, [aa[i]["user_id"] for i in ids],
                                   repetitions=repetitions, seed=seed)
    return result


def verify_calibration_reference(calibration, reference_hash, rank_metrics):
    if not reference_hash or calibration.get("policy_adapter_sha256") != reference_hash:
        raise EvidenceError("Calibration SFT identity differs from the compared runs' shared SFT reference")
    cm = calibration.get("calibration_source", {}).get("scoring_parameters")
    if any(m.get("scoring_parameters") != cm for m in rank_metrics):
        raise EvidenceError("Calibration and measured slate scores use different forward/scoring protocols")


def _ranking(path, args, sources, warnings):
    m = load_metrics(path, require_ranking_protocol=True)
    if m is None:
        raise EvidenceError(f"Completed fixed-pad prompt-slate ranking is missing: {path}")
    _requested(m, args)
    rows = read_candidate_mass(path)
    if not rows:
        raise EvidenceError(f"Candidate scores are missing: {path}")
    users = [r["user_id"] for r in rows]
    stats = {name: metric(m, field) for name, field in (
        ("accuracy", "overall_accuracy"), ("ndcg10", "ndcg_at_10"), ("mrr", "mrr"))}
    expected = sum(r["ground_truth_rank"] == 1 for r in rows) / len(rows)
    if not math.isclose(expected, stats["accuracy"]["mean"], abs_tol=1e-10):
        raise EvidenceError("Candidate rows disagree with archived ranking Accuracy")
    for key, field in (("slate_mass", "z_slate"), ("mass_nll", "mass_nll"),
                       ("outside_slate_risk", "outside_slate_risk")):
        stats[key] = cluster_mean([r[field] for r in rows], users,
                                 repetitions=args.bootstrap_samples, seed=args.seed)
    warning_rows = sum(bool(r["warnings"]) for r in rows)
    if warning_rows:
        warnings.append(f"{path}: {warning_rows} rows have numerical warnings; see scored-row audit")
    sources.extend(source_record(path / name) for name in ("metrics.json", "candidate_scores.jsonl"))
    return stats, m, rows


def motivation(args):
    paths = discover(args.dataset, args.seed, args.eval_root, args.train_root,
                     args.split, args.model, args.registry)
    sources, warnings, pending = [], [], []
    budget = _calibration(args, None, warnings, sources)
    stages, configs, all_meta, gens_by_mode = [], {}, [], {"greedy": [], "sample10": []}
    for key, label in STAGES:
        p = paths[key]
        stats, rank, rows = _ranking(p["ranking_dir"], args, sources, warnings)
        c = _config(rank)
        configs[key] = c
        row = dict(stats, key=key, label=label, batch=_batch(c))
        group = [rank]
        for mode in gens_by_mode:
            row[mode], gm = _generation(p["generation_dirs"][mode], mode)
            if gm is None:
                pending.append(f"{key}/{mode}")
            else:
                _requested(gm, args)
                sources.append(source_record(p["generation_dirs"][mode] / "metrics.json"))
                group.append(gm)
                gens_by_mode[mode].append(gm)
        warnings.extend(check_compatible(group, same_policy=True))
        all_meta.extend(group)
        stages.append(row)
    _validate_factorial(configs, budget, warnings)
    if None in {r["batch"] for r in stages} or len({r["batch"] for r in stages}) != 1:
        raise EvidenceError("Stage comparison needs verified identical effective global batch sizes")
    for field in ("seed", "warmup_ratio", "weight_decay", "load_in_4bit", "lora_r", "lora_alpha",
                  "lora_dropout", "checkpoint_selection", "selected_checkpoint_step",
                  "max_steps", "max_train_samples", "max_validation_samples", "optimizer_name",
                  "lr_scheduler_type", "max_grad_norm", "effective_adapter_config",
                  "support_valid_set", "slate_mass_valid_set"):
        if len({json.dumps(c.get(field), sort_keys=True) for c in configs.values()}) > 1:
            raise EvidenceError(f"Stage comparison also changes {field}")
    dual_configs = [c for c in configs.values() if c.get("slate_mass_mode") == "dual"]
    for field in ("slate_mass_dual_init", "slate_mass_dual_lr", "slate_mass_dual_max", "slate_mass_budget_rule"):
        if len({json.dumps(c.get(field), sort_keys=True) for c in dual_configs}) > 1:
            raise EvidenceError(f"Dual-Mass stages also change {field}")
    rank_weight = float(configs[STAGES[-1][0]]["lambda_rank"])
    stages[-1]["label"] = f"+ LPR\n({rank_weight:g})"
    for mode, groups in gens_by_mode.items():
        warnings.extend(check_compatible(groups, same_decode=True))

    sweep_root = (args.sweep_eval_root or args.eval_root / "V2LambdaRankSweepObservedUnion" /
                  f"{args.model}_{args.dataset}" / f"seed{args.seed}")
    sweep, sweep_configs, sweep_rows, sweep_meta = [], [], {}, []
    for value in sorted(args.lambdas):
        # Existing directories use 001/003/005 for .01/.03/.05, not milli-units.
        tag = f"{int(round(value * 100)):03d}"
        path = sweep_root / f"lambda_rank_{tag}" / args.split / f"{args.split}_candidate_ranking"
        if not (path / "metrics.json").is_file():
            pending.append(f"lambda={value:g}/ranking")
            continue
        stats, rank, rows = _ranking(path, args, sources, warnings)
        c = _config(rank)
        sweep.append(dict(stats, lambda_rank=value, batch=_batch(c)))
        sweep_configs.append(c)
        sweep_rows[value] = rows
        sweep_meta.append(rank)
    if sweep:
        validate_sweep(sweep_configs, [r["lambda_rank"] for r in sweep], budget)
        # Policies differ, while reference and frozen prompts must be identical.
        refs = {m.get("reference_adapter_provenance", {}).get("content_sha256") for m in sweep_meta}
        if len(refs) != 1 or None in refs:
            raise EvidenceError("Lambda sweep has missing or different SFT reference identities")
        hashes = [m.get("policy_adapter_sha256") for m in sweep_meta]
        if len(set(hashes)) != len(hashes) or None in hashes:
            raise EvidenceError("Sweep aliases the same or an unidentified policy")
    all_meta.extend(sweep_meta)
    warnings.extend(_compatibility(all_meta))
    rank_metas = [m for m in all_meta if m.get("scoring_parameters")]
    refs = {m.get("reference_adapter_provenance", {}).get("content_sha256") for m in rank_metas}
    if len(refs) != 1 or None in refs:
        raise EvidenceError("Compared stages/sweep do not share a verified SFT reference")
    if budget is not None:
        cal_path = next(Path(s["path"]) for s in sources if Path(s["path"]).name == "slate_mass_calibration.json")
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        verify_calibration_reference(calibration, next(iter(refs)), rank_metas)
        warnings.extend(check_compatible([load_metrics(cal_path.parent, require_ranking_protocol=True), *rank_metas]))
    scopes = {m.get("catalog_scope") for groups in gens_by_mode.values() for m in groups}
    if len(scopes) > 1:
        raise EvidenceError("Generation catalog scope differs between mechanism stages")
    for c in [*configs.values(), *sweep_configs]:
        if c.get("support_source") == "on_policy" and scopes and c.get("support_catalog_scope") not in scopes:
            raise EvidenceError("Training-support and evaluated catalog scope differ")
    if pending and not args.allow_partial:
        raise EvidenceError("Required evidence pending: " + ", ".join(pending))
    selected = args.highlight_lambda
    paired = []
    if selected in sweep_rows:
        for other, rows in sweep_rows.items():
            if other != selected:
                paired.append({"selected_lambda": selected, "comparator_lambda": other,
                               "differences": paired_ranking(sweep_rows[selected], rows,
                                                              seed=args.seed, repetitions=args.bootstrap_samples)})
    elif sweep:
        raise EvidenceError("Highlighted lambda has no measured ranking result")
    warnings.extend([
        "Lambda highlight is validation-selected, not proof of significant superiority or held-out test performance.",
        "Sweep ranking alone does not establish free-generation catalog violation rates.",
        "Mean -log slate mass and mean outside-slate risk summarize different distributions.",
        "A validation calibration budget is a reference, not proof of held-out constraint satisfaction.",
        "Stage comparison and lambda sweep are separate controlled groups; never merge unequal batches.",
    ])
    return dict(kind="motivation", dataset=args.dataset, seed=args.seed, split=args.split,
                catalog_scope=next(iter(scopes), "unavailable"), n_examples=all_meta[0]["n_examples"],
                budget_nats=budget, ablations=stages, sweep=sweep, highlight_lambda=selected,
                paired_comparisons=paired, sources=sources, warnings=sorted(set(warnings)), pending=pending,
                training_configs={**configs, **{f"lambda_{r['lambda_rank']:g}": c for r, c in zip(sweep, sweep_configs)}})


def problem(args):
    data = checkpoints(args)
    data["warnings"].extend(validate_trajectory_identity(data, args))
    for curve in data["curves"]:
        if curve["training_k"] not in (1, 3):
            raise EvidenceError("Research problem curves expect legacy DPO K=1 or S-DPO K=3")
    meta = [c["manifest"].get("training_metadata", {}) for c in data["curves"]]
    for key in ("batch_size", "gradient_accumulation_steps", "num_train_epochs"):
        values = {m.get(key) for m in meta}
        if None in values:
            data["warnings"].append(f"Checkpoint archive lacks {key}; do not assert compute matching")
        elif len(values) > 1:
            raise EvidenceError(f"Overlaid step trajectories differ in {key}; plot separately")
    return data


def logs(args):
    dirs = [args.dpo_run or args.train_root / "DPO" / f"{args.model}_{args.dataset}" / f"seed{args.seed}_k1",
            args.sdpo_run or args.train_root / "SDPO" / f"{args.model}_{args.dataset}" / f"seed{args.seed}_k3"]
    curves, warnings, sources = [], [], []
    for path, k in zip(dirs, (1, 3)):
        t = read_training(path)
        c = t["run_config"]
        if not t["records"] or c.get("neg_num") != k or c.get("seed") != args.seed:
            raise EvidenceError(f"Need actual structured logs and verified K={k}, seed={args.seed}: {path}")
        if int(c.get("objective_schema_version", 1)) != 1 or c.get("support_source", "none") != "none":
            raise EvidenceError("Log diagnostics expect plain legacy DPO/S-DPO")
        if any(float(c.get(key, 0)) for key in ("lambda_nll", "lambda_floor", "lambda_support")):
            raise EvidenceError("Log diagnostics found an extra training objective")
        dataset = c.get("dataset")
        if dataset is not None and dataset != args.dataset:
            raise EvidenceError("Log dataset differs from requested figure dataset")
        values = {}
        for short, field in (("loss", "loss/preference"), ("chosen", "rewards/chosen"),
                             ("rejected", "rewards/rejected_mean")):
            for split in ("train", "eval"):
                values[f"{short}_{split}"] = series(t, field, split=split, x="step")
        if not any(len(p) >= 2 for p in values.values()):
            raise EvidenceError(f"Insufficient logged measurements: {path}")
        for key, points in values.items():
            if not points:
                warnings.append(f"K={k}: missing {key}; not imputed")
        curves.append(dict(label="DPO (K=1)" if k == 1 else "S-DPO (K=3)",
                           training_k=k, values=values, run_config=c))
        warnings.extend(t["warnings"])
        sources.extend([source_record(t["source"]), source_record(path / "run_config.json")])
    warnings.extend(validate_log_identity(curves, args))
    return dict(kind="logs", dataset=args.dataset, seed=args.seed, split="logged train/validation",
                curves=curves, sources=sources, pending=[], warnings=sorted(set(warnings)))
