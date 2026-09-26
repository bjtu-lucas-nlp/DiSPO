"""Assemble comparable measured evidence and reproducible plotting tables."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .evidence import (EvidenceError, discover, load_metrics, check_compatible,
                       read_candidate_mass, read_greedy_exits, source_record, sha256_file)
from .statistics import cluster_mean

OLD = ["sft", "continued_sft", "dpo_k1", "sdpo_k3"]
SUFFIXES = ["compute_matched", "lpr_full_slate", "dual_mass_full_slate",
            "lpr_full_slate_dual_mass_full_slate"]
V2 = [f"{family}_v2_{suffix}" for family in ("sdpo", "dehall") for suffix in SUFFIXES]
DISPLAY = {"movielens": "MovieLens", "yelp": "Yelp", "amazon_book": "Amazon Book",
           "amazon_movie": "Amazon Movie", "amazon_cd": "Amazon CD"}


def _metric(metrics, name):
    if metrics is None:
        return None
    result = metrics.get("metrics", {}).get(name)
    if not isinstance(result, dict) or not math.isfinite(float(result.get("mean", float("nan")))):
        raise EvidenceError(f"Missing/nonfinite formal metric {name}")
    return result


def _config(metrics):
    return (metrics or {}).get("policy_training_run_provenance", {}).get("training_config", {})


def _calibration(args, sft_metrics, warnings, sources):
    if args.calibration_json:
        path = Path(args.calibration_json)
    else:
        root = (args.eval_root / "V2FullSlateCalibrationFixedPad20" /
                f"{args.model}_{args.dataset}" / f"seed{args.seed}")
        candidates = [root / f"sft_prompt_slate20_fixedpad{suffix}" /
                      "validation_candidate_ranking" / "slate_mass_calibration.json"
                      for suffix in ("_v2", "")]
        path = next((p for p in candidates if p.is_file()), None)
    if path is None or not path.is_file():
        if args.calibration_json:
            raise EvidenceError(f"Explicit calibration file does not exist: {path}")
        warnings.append("No calibration JSON found; budget not invented or recalibrated.")
        return None
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("coherent_prompt_slate_scoring_verified") is not True:
        raise EvidenceError("Calibration did not verify coherent prompt-slate scoring")
    if calibration.get("dataset") != args.dataset or calibration.get("split") != "validation":
        raise EvidenceError("Calibration must use the requested dataset's validation split")
    if sft_metrics and calibration.get("policy_adapter_sha256") != sft_metrics.get("policy_adapter_sha256"):
        raise EvidenceError("Calibration SFT differs from the plotted SFT")
    source = calibration.get("calibration_source", {})
    for name, field in [("metrics.json", "ranking_metrics_json_sha256"),
                        ("candidate_scores.jsonl", "candidate_scores_jsonl_sha256")]:
        sibling = path.parent / name
        if not sibling.is_file() or sha256_file(sibling) != source.get(field):
            raise EvidenceError(f"Calibration input missing or hash mismatch: {sibling}")
        sources.append(source_record(sibling))
    cm = load_metrics(path.parent, require_ranking_protocol=True)
    if sft_metrics:
        # Test plots may legitimately use another split than calibration.
        if args.split == "validation":
            warnings.extend(check_compatible([sft_metrics, cm], same_policy=True))
        if sft_metrics.get("scoring_parameters") != cm.get("scoring_parameters"):
            raise EvidenceError("Calibration and plotted SFT scoring settings differ")
    budget = float(calibration["mean_mass_nll_nats"])
    if not math.isfinite(budget) or budget < 0:
        raise EvidenceError("Invalid calibration budget")
    sources.append(source_record(path))
    return budget


def _validate_factorial(configs, budget, warnings):
    """Do not label unrelated hyperparameter changes a 2x2x2 ablation."""
    shared = ["beta", "neg_num", "rank_temperature", "candidate_forward_mode", "batch_size",
              "eval_batch_size", "gradient_accumulation_steps", "learning_rate", "num_train_epochs",
              "cutoff_len", "max_prompt_length", "max_response_length", "preference_micro_batch_size",
              "rank_candidate_source", "rank_candidate_order"]
    active = [c for c in configs.values() if c]
    for name in shared:
        values = {json.dumps(c.get(name), sort_keys=True) for c in active}
        if len(values) > 1:
            raise EvidenceError(f"V2 arms have different {name}; not the same factorial setting")
    rank_weights, prefix_weights, dual_budgets = set(), set(), set()
    for key, c in configs.items():
        if not c:
            raise EvidenceError(f"{key}: training settings unavailable; cannot verify module labels")
        use_rank, use_mass, use_prefix = "lpr" in key, "dual_mass" in key, key.startswith("dehall")
        if (float(c.get("lambda_rank", 0)) > 0) != use_rank:
            raise EvidenceError(f"LPR flag/weight disagree with arm name: {key}")
        if (c.get("slate_mass_mode") == "dual") != use_mass:
            raise EvidenceError(f"Mass mode disagrees with arm name: {key}")
        if (float(c.get("lambda_support", 0)) > 0 and c.get("support_source") == "on_policy") != use_prefix:
            raise EvidenceError(f"On-policy prefix loss disagrees with arm name: {key}")
        if float(c.get("rank_temperature", 1)) != 1:
            raise EvidenceError("The figure's conditional-ranking formula requires rank_temperature=1")
        if c.get("neg_num") != 3:
            raise EvidenceError("The eight-arm figure requires matched K=3 preference comparisons")
        for extra in ("lambda_nll", "lambda_floor", "lambda_sequence_nll"):
            if float(c.get(extra, 0)) != 0:
                raise EvidenceError(f"Unexpected extra loss {extra} in factorial arm {key}")
        if c.get("rank_loss") != ("policy_listnet" if use_rank else "none"):
            raise EvidenceError(f"Unexpected ranking loss in {key}")
        if c.get("slate_mass_scope") != ("current_slate" if use_mass else "none"):
            raise EvidenceError(f"Unexpected mass scope in {key}")
        if use_rank:
            rank_weights.add(float(c["lambda_rank"]))
        if use_prefix:
            prefix_weights.add(float(c["lambda_support"]))
        if use_mass:
            dual_budgets.add(float(c["slate_mass_budget"]))
    for name, values in [("LPR weights", rank_weights), ("prefix weights", prefix_weights), ("dual budgets", dual_budgets)]:
        if len(values) > 1:
            raise EvidenceError(f"V2 arms use different {name}; use separate sweep figures")
    prefix_configs = [c for k, c in configs.items() if k.startswith("dehall") and c]
    for name in ("support_prefix_mode", "support_reduction", "support_ooc_only", "max_support_prefixes",
                 "support_warmup_steps", "sample_max_new_tokens", "sample_temperature", "sample_top_p",
                 "sample_do_sample", "support_catalog_scope"):
        if len({json.dumps(c.get(name), sort_keys=True) for c in prefix_configs}) > 1:
            raise EvidenceError(f"DeHall arms have different {name}")
    for name in ("sha256", "scope"):
        if len({c.get("support_catalog_provenance", {}).get(name) for c in prefix_configs}) > 1:
            raise EvidenceError(f"DeHall arms have different support catalog {name}")
    if budget is not None and dual_budgets and not all(math.isclose(budget, b, rel_tol=1e-6, abs_tol=1e-8) for b in dual_budgets):
        raise EvidenceError("Plotted calibration reference is not the dual budget used by these arms")
    return {"lambda_rank": next(iter(rank_weights), None), "lambda_support": next(iter(prefix_weights), None),
            "dual_budget": next(iter(dual_budgets), None), "rank_temperature": 1., "preference_k": 3}


def assemble(args):
    registry = discover(args.dataset, args.seed, args.eval_root, args.train_root,
                        args.split, args.model, args.registry)
    models, sources, warnings, ranking_sources, generation_sources = {}, [], [], [], []
    all_metrics, per_prompt, training = {}, {}, {}
    for key, paths in registry.items():
        if key not in OLD + V2:
            continue  # Legacy DeHall is not a panel input; do not require an unrelated rerun.
        print(f"Checking {key} ...", flush=True)
        rank = load_metrics(paths["ranking_dir"], require_ranking_protocol=True)
        gens = {mode: load_metrics(directory) for mode, directory in paths["generation_dirs"].items()}
        if gens["sample10"]:
            decode = gens["sample10"].get("decoding_parameters", {})
            if (decode.get("decode_mode"), decode.get("num_beams"), decode.get("num_return_sequences")) != ("sample", 1, 10):
                raise EvidenceError(f"Expected unconstrained sample-10 evaluation: {key}")
        warnings.extend(check_compatible([rank, *gens.values()], same_policy=True))
        row = {"label": paths["label"], "accuracy": _metric(rank, "overall_accuracy"),
               "greedy_cv": _metric(gens["greedy"], "strict_catalog_violation_top1"),
               "sample_cv": _metric(gens["sample10"], "strict_catalog_violation_rate"),
               "slate_mass": None, "mass_nll": None, "reward_margin": None}
        candidate_rows = read_candidate_mass(paths["ranking_dir"]) if rank else None
        if candidate_rows:
            user_ids = [r["user_id"] for r in candidate_rows]
            for output, field in [("slate_mass", "z_slate"), ("mass_nll", "mass_nll"), ("reward_margin", "reward_min_margin")]:
                values = [r[field] for r in candidate_rows]
                if all(v is not None for v in values):
                    row[output] = cluster_mean(values, user_ids, repetitions=args.bootstrap_samples, seed=args.seed)
            empirical_accuracy = sum(r["ground_truth_rank"] == 1 for r in candidate_rows) / len(candidate_rows)
            if not math.isclose(empirical_accuracy, row["accuracy"]["mean"], abs_tol=1e-10):
                raise EvidenceError(f"Candidate rows and ranking Accuracy disagree: {key}")
            for r in candidate_rows:
                warnings.extend(f"{key}/{r['id']}: {w}" for w in r["warnings"])
            per_prompt[key] = candidate_rows
        if gens["greedy"]:
            row["greedy_exits"] = read_greedy_exits(paths["generation_dirs"]["greedy"])
            row["generation_horizon"] = gens["greedy"]["decoding_parameters"]["max_new_tokens"]
        else:
            row["greedy_exits"] = []
        row["metadata"] = {"ranking": rank, **gens}
        models[key] = row
        all_metrics[key] = {"ranking": rank, **gens}
        ranking_sources.append(rank)
        generation_sources.extend(gens.values())
        for directory, metrics in [(paths["ranking_dir"], rank), *[(paths["generation_dirs"][m], v) for m, v in gens.items()]]:
            if metrics is None:
                continue
            for filename in ["metrics.json", "candidate_scores.jsonl", "per_example.csv", "ranking_config.json", "generation_config.json"]:
                path = directory / filename
                if path.is_file():
                    sources.append(source_record(path))
        if args.with_training:
            from .training import read_training
            t = read_training(paths["training_dir"])
            training[key] = t
            warnings.extend(f"{key}: {w}" for w in t["warnings"])
            if t["source"]:
                sources.append(source_record(t["source"]))

    warnings.extend(check_compatible([*ranking_sources, *generation_sources]))
    for mode in ("greedy", "sample10", "beam10"):
        warnings.extend(check_compatible([m[mode] for m in all_metrics.values()], same_decode=True))
    actual = [m for m in ranking_sources + generation_sources if m is not None]
    if not actual:
        raise EvidenceError("No completed evaluations found; training completion alone is not evaluation evidence")
    for m in actual:
        if m.get("dataset") != args.dataset or m.get("split") != args.split:
            raise EvidenceError("Requested dataset/split disagrees with discovered metrics")
    base_ids = {m.get("base_model_provenance", {}).get("identity_sha256") for m in actual}
    if len(base_ids - {None}) > 1:
        raise EvidenceError("Compared models use different base checkpoints")
    seed_ids = {m.get("training_seed") for m in actual if m.get("training_seed") is not None}
    if seed_ids and seed_ids != {args.seed}:
        raise EvidenceError(f"Training seeds do not match requested seed: {seed_ids}")
    scopes = {m.get("catalog_scope") for m in generation_sources if m}
    scope = next(iter(scopes), "catalog scope unavailable")
    scope_label = "observed-union diagnostic" if scope == "observed_union" else str(scope).replace("_", " ")
    sft = all_metrics["sft"]["ranking"]
    initializations = {all_metrics[k]["ranking"].get("sft_initialization_adapter_sha256")
                       for k in V2 if all_metrics[k]["ranking"]}
    if len(initializations) > 1 or (initializations and sft and initializations != {sft.get("policy_adapter_sha256")}):
        raise EvidenceError("V2 arms are not initialized from the identical plotted SFT")
    beta_values = set()
    for key in ("dpo_k1", "sdpo_k3"):
        m = all_metrics[key]["ranking"]
        if m and models[key]["reward_margin"]:
            reference = m.get("reference_adapter_provenance", {}).get("content_sha256")
            if not sft or not reference or reference != sft.get("policy_adapter_sha256"):
                raise EvidenceError("Margin zero baseline requires the identical plotted SFT reference")
            beta_values.add(m.get("reward_diagnostic_protocol", {}).get("beta"))
    if len(beta_values) > 1:
        raise EvidenceError("DPO and S-DPO reward margins use different beta values")
    budget = _calibration(args, sft, warnings, sources)
    factorial = _validate_factorial({k: _config(all_metrics[k]["ranking"]) for k in V2 if all_metrics[k]["ranking"]}, budget, warnings)
    missing = []
    for key in OLD:
        for field in ["accuracy", "greedy_cv", "slate_mass", "greedy_exits"]:
            if models[key].get(field) is None or models[key].get(field) == []:
                missing.append(f"{key}/{field}")
    for key in ("dpo_k1", "sdpo_k3"):
        if models[key]["reward_margin"] is None:
            missing.append(f"{key}/reward_margin")
    for key in V2:
        for field in ["accuracy", "mass_nll", "sample_cv"]:
            if models[key][field] is None:
                missing.append(f"{key}/{field}")
    if missing and not args.allow_partial:
        raise EvidenceError("Required evaluations pending (use --allow_partial for a labelled preview): " + ", ".join(missing))
    sample_meta = next((m["sample10"] for k, m in all_metrics.items() if k in V2 and m["sample10"]), None)
    d = (sample_meta or {}).get("decoding_parameters", {})
    sampler = "nucleus" if d and float(d.get("top_p", 1)) < 1 else "sampling"
    sample_label = f"{sampler}, T={d.get('temperature', '?'):g}, p={d.get('top_p', '?'):g}" if d else "sample-10 (metadata pending)"
    n = actual[0]["n_examples"]
    clusters = next((m.get("bootstrap", {}).get("n_clusters") for m in actual if m.get("bootstrap", {}).get("n_clusters")), None)
    return {"models": models, "registry": registry, "sources": sources, "warnings": sorted(set(warnings)),
            "missing": missing, "calibration_budget": budget, "factorial_settings": factorial,
            "sample_label": sample_label, "dataset": args.dataset, "split": args.split, "seed": args.seed,
            "n_examples": n, "n_clusters": clusters, "catalog_scope": scope,
            "scope_label": f"{DISPLAY.get(args.dataset, args.dataset)} · {args.split} · seed {args.seed} · n={n:,} · {scope_label}"}, per_prompt, training


def write_tables(data, per_prompt, output):
    fields = ["method", "metric", "mean", "ci95_low", "ci95_high", "unit", "status"]
    with (output / "figure_values.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key, row in data["models"].items():
            for metric in ["accuracy", "greedy_cv", "sample_cv", "slate_mass", "mass_nll", "reward_margin"]:
                stat = row.get(metric)
                writer.writerow({"method": key, "metric": metric, "mean": stat["mean"] if stat else "",
                    "ci95_low": stat.get("ci95_low") if stat else "", "ci95_high": stat.get("ci95_high") if stat else "",
                    "unit": "nats" if metric == "mass_nll" else "beta-scaled log-ratio" if metric == "reward_margin" else "fraction",
                    "status": "measured" if stat else "missing"})
    with (output / "slate_mass_per_prompt.jsonl").open("w", encoding="utf-8") as f:
        for key, rows in per_prompt.items():
            for row in rows:
                f.write(json.dumps({"method": key, **row}, ensure_ascii=False, allow_nan=False) + "\n")
    compact = {**data, "models": {k: {f: v for f, v in r.items() if f not in ("greedy_exits", "metadata")}
                                  for k, r in data["models"].items()}}
    compact["source_metadata"] = {k: r["metadata"] for k, r in data["models"].items()}
    (output / "source_manifest.json").write_text(json.dumps(compact, indent=2, ensure_ascii=False,
                                                            default=str, allow_nan=False) + "\n", encoding="utf-8")
