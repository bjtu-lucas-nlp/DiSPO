#!/usr/bin/env python3
"""Paper figures from measured checkpoints, matched stages, and structured logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dehall-paper-matplotlib"))

from paper_figures.dynamics import problem, motivation, logs
from paper_figures.evidence import EvidenceError, source_record


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure", required=True, choices=("problem", "motivation", "logs"))
    p.add_argument("--dataset", default="movielens")
    p.add_argument("--seed", type=int, default=1958)
    p.add_argument("--model", default="mistral")
    p.add_argument("--split", choices=("validation",), default="validation")
    p.add_argument("--eval_root", type=Path, default=PROJECT / "../../evaluation_result/DeHall_LegacyNoise1")
    p.add_argument("--train_root", type=Path, default=PROJECT / "../../save_model/DeHall_LegacyNoise1")
    p.add_argument("--registry", type=Path, help="Optional existing evidence registry overrides")
    p.add_argument("--trajectory", nargs="+", type=Path, help="Measured checkpoint_trajectory.json files")
    p.add_argument("--labels", nargs="+", help="One label per measured trajectory")
    p.add_argument("--dpo_run", type=Path)
    p.add_argument("--sdpo_run", type=Path)
    p.add_argument("--sweep_eval_root", type=Path, help="Directory containing lambda_rank_001/003/005")
    p.add_argument("--lambdas", nargs="+", type=float, default=[.01, .03, .05])
    p.add_argument("--highlight_lambda", type=float, default=.03)
    p.add_argument("--calibration_json", type=Path)
    p.add_argument("--bootstrap_samples", type=int, default=10000)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--allow_partial", action="store_true", help="Label missing evidence explicitly; never replace it with zero")
    p.add_argument("--audit_only", action="store_true", help="Validate/export measured data without authoring any figures")
    args = p.parse_args(argv)
    if args.bootstrap_samples < 100:
        p.error("--bootstrap_samples must be >=100")
    if args.labels and len(args.labels) != len(args.trajectory or []):
        p.error("--labels must match --trajectory")
    if args.figure == "problem" and not args.trajectory:
        p.error("--figure problem requires measured --trajectory manifests")
    if len(set(args.lambdas)) != len(args.lambdas) or any(
        not math.isfinite(v) or v <= 0 or not math.isclose(v * 100, round(v * 100), abs_tol=1e-9)
        for v in args.lambdas
    ):
        p.error("Use distinct positive hundredth-resolution lambda values, e.g. .01 .03 .05")
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        p.error("Output exists and is nonempty; use a fresh plot directory. No previous figure will be overwritten.")
    return args


def caption(kind):
    if kind == "problem":
        return r"""\textbf{Preference progress and catalog-support drift over training.}
(a) Minimum SFT-relative reward margin against all unchosen displayed candidates,
averaged over prompts; this is a common full-slate diagnostic, not the K-dependent training loss.
(b) EOS-inclusive, unnormalized policy-ranking Accuracy within the displayed slate.
(c) Mean exact probability mass of complete slate-item strings, including EOS.
(d) Strict catalog-string violation rate of unconstrained greedy generation.
Checkpoint outcomes are measured on the same full validation set at saved optimizer steps;
step zero is the common evaluated SFT initialization (its reward margin is zero by reference identity).
Lines only connect measurements;
no checkpoint, temporal smoothing, or monotone trend is imputed.
Error bars are pointwise 95\% prompt-weighted user-cluster bootstrap intervals at one training seed,
not simultaneous confidence bands or uncertainty over training seeds.
Slate mass is not catalog mass, and greedy violations are not ancestral-policy probability estimates.
Observed-union catalog results, where applicable, are diagnostic membership checks rather than
verified rates of fabricated entities. Interpret trends from actual curves, not from the title alone.
"""
    if kind == "motivation":
        return r"""\textbf{Complementary support controls and ranking trade-offs.}
(a) Mean negative log slate mass across matched S-DPO, Prefix, Prefix+Dual-Mass,
and Prefix+Dual-Mass+LPR endpoints; the dashed line is the SFT-calibrated budget,
not a claim that the held-out constraint is satisfied.
(b) Strict catalog-string violation rates under greedy and nucleus sample-10 decoding;
sample-10 aggregates over all returned outputs, not the per-prompt any-invalid event.
(c) A separate full-method validation sweep of the LPR coefficient, holding its own training
configuration fixed. Highlighting a validation-selected coefficient does not establish statistical
superiority or held-out test performance; paired user-cluster differences are exported separately.
The stage comparison and sweep may have different effective batch sizes and optimizer-step counts;
they are not pooled into one matched ablation. Categorical stages are not a training trajectory.
Error bars are user-cluster intervals at a single training seed. No free-generation result is
inferred for sweep runs that only have ranking evaluations. Observed-union scope is retained.
"""
    return r"""\textbf{Recorded optimization diagnostics.}
Raw training and validation preference losses and chosen/rejected SFT-relative rewards
at their actual logged optimizer steps. Training curves are unsmoothed; validation markers
are distinct evaluations. DPO uses K=1 and S-DPO uses K=3, so their absolute preference-loss
values and K-dependent negative summaries are not interchangeable.
These teacher-forced optimization signals cannot alone establish catalog mass or free-generation
violation probability. They accompany, rather than replace, checkpoint-based drift measurements.
Missing measurements and inactive support placeholders are never drawn as zeros.
"""


def write_tables(data, output):
    rows = []
    def add(group, method, axis, name, stat):
        if stat is not None:
            rows.append(dict(group=group, method=method, x=axis, metric=name,
                             **{k: stat.get(k) for k in ("mean", "ci95_low", "ci95_high")}))
    if data["kind"] == "steps":
        for curve in data["curves"]:
            for point in curve["points"]:
                for metric in ("margin", "accuracy", "slate_mass", "greedy"):
                    add("checkpoint", curve["label"], point["step"], metric, point[metric])
    elif data["kind"] == "motivation":
        for group, values in (("matched_stages", data["ablations"]), ("lambda_sweep", data["sweep"])):
            for row in values:
                for metric in ("accuracy", "ndcg10", "mrr", "slate_mass", "mass_nll",
                               "outside_slate_risk", "greedy", "sample10"):
                    add(group, row.get("key", "full_method"), row.get("lambda_rank"), metric, row.get(metric))
        for pair in data["paired_comparisons"]:
            for metric, stat in pair["differences"].items():
                add("paired_selected_minus_other", f"{pair['selected_lambda']:g} minus {pair['comparator_lambda']:g}",
                    None, metric, stat)
    else:
        for curve in data["curves"]:
            for metric, points in curve["values"].items():
                for step, value in points:
                    add("training_log", curve["label"], step, metric, {"mean": value})
    with (output / "figure_values.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "method", "x", "metric", "mean", "ci95_low", "ci95_high"])
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    data = {"problem": problem, "motivation": motivation, "logs": logs}[args.figure](args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = []
    if not args.audit_only:
        from paper_figures.dynamics_render import research_figure, motivation_figure, log_figure
        files = {"problem": research_figure, "motivation": motivation_figure, "logs": log_figure}[args.figure](
            data, args.output_dir)
    write_tables(data, args.output_dir)
    data.update(command_arguments=vars(args), output_files=files)
    data["code_sources"] = [source_record(path) for path in [
        Path(__file__), PROJECT / "scripts/evaluate_drift_checkpoints.py",
        *sorted((PROJECT / "paper_figures").glob("*.py"))]]
    (args.output_dir / "figure_source_manifest.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "caption.tex").write_text(caption(args.figure), encoding="utf-8")
    (args.output_dir / "plot_status.json").write_text(json.dumps(dict(
        completed=True, figure=args.figure, audit_only=args.audit_only,
        partial=bool(data["pending"]), pending=data["pending"], files=files), indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.figure}: {args.output_dir}")
    for warning in data["warnings"]:
        print("WARNING: " + warning)


if __name__ == "__main__":
    try:
        main()
    except (EvidenceError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
