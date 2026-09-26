#!/usr/bin/env python3
"""One plotting entry: endpoint evidence, evaluated checkpoints, or log proxies."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dehall-paper-matplotlib"))

from paper_figures.drift import endpoints, checkpoints, logs
from paper_figures.evidence import EvidenceError


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["endpoints", "steps", "logs"], default="endpoints")
    p.add_argument("--dataset", default="movielens")
    p.add_argument("--seed", type=int, default=1958)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--model", default="mistral")
    p.add_argument("--eval_root", type=Path, default=PROJECT / "../../evaluation_result/DeHall_LegacyNoise1")
    p.add_argument("--train_root", type=Path, default=PROJECT / "../../save_model/DeHall_LegacyNoise1")
    p.add_argument("--registry", type=Path)
    p.add_argument("--trajectory", nargs="+", type=Path, help="checkpoint_trajectory.json files created by evaluate_drift_checkpoints")
    p.add_argument("--run_dirs", nargs="+", type=Path, help="Exact DPO / SDPO run directories, logs mode only")
    p.add_argument("--labels", nargs="+", help="Optional display labels, one per run/trajectory")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--bootstrap_samples", type=int, default=10000)
    p.add_argument("--allow_partial", action="store_true", help="Allow missing decoder/trajectory points, never invalid or fabricated evidence")
    p.add_argument("--force", action="store_true", help="Replace this tool's generated outputs, not source evaluations")
    args = p.parse_args()
    if args.bootstrap_samples < 100:
        p.error("--bootstrap_samples must be >=100")
    if args.labels and len(args.labels) != len(args.trajectory or args.run_dirs or []):
        p.error("--labels must match the number of trajectories/run directories")
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.force:
        p.error("Output directory is not empty. Use another directory or --force.")
    return args


def captions(kind):
    if kind == "endpoints":
        return r"""\textbf{Preference gains do not guarantee catalog grounding.}
(a) Mean minimum reference-relative reward margin against all unchosen prompt-slate items,
using the same SFT reference and reward scale for DPO and S-DPO.
(b) EOS-inclusive candidate-ranking Accuracy (open circles) and strict catalog-valid rate
under unconstrained greedy generation (filled squares) are distinct readouts of the same policy.
(c) Strict catalog-violation fractions across all returned outputs under greedy, free beam-10,
and nucleus sample-10 decoding; these are not per-prompt any-invalid rates.
The comparison concerns trained checkpoints, not an observed training-time trajectory.
Error bars are 95\% prompt-weighted user-cluster bootstrap intervals, not training-seed variability.
Catalog claims retain the declared observed-union diagnostic scope where applicable;
decoder-specific violation rates are not direct estimates of whole-policy catalog probability mass.
"""
    if kind == "steps":
        return r"""\textbf{Tracking catalog-grounding failure during preference optimization.}
Every marker is an actual checkpoint evaluated on the same full validation split with the same
EOS-inclusive prompt-slate scorer, reference policy and greedy decoder. Preference optimizer step
zero is the evaluated SFT initialization. The three panels report full-slate reference-relative
reward margin, absolute probability of the valid prompt slate, and empirical greedy catalog
violation. The SFT reward margin is zero by reference identity. Lines connect measurements only;
there is no fitted trajectory, smoothing, or imputed checkpoint. Legacy best-selected final
adapters are not relabelled as the last training step. Slate mass is not global catalog mass.
Error bars are user-cluster intervals at one training seed. The figure must be interpreted according
to its actual measured trends, not as a prespecified claim that every curve is monotone.
"""
    return r"""\textbf{Validation-log diagnostics during preference optimization.}
These are recorded validation log points at actual optimizer steps, not checkpoint free-generation
evaluations. Logged preference margins use each method's training negative count K and are not
common-slate measures across DPO and S-DPO. Chosen-item log ratios and teacher-forced chosen-prefix
hazards are mechanism proxies, not catalog mass or free-generation violation probabilities.
Inactive training-support placeholder values are not used. No smoothing or invented steps are applied.
"""


def write_values(data, output):
    fields = ["method", "step", "metric", "mean", "ci95_low", "ci95_high"]
    with (output / "drift_values.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        if data["kind"] == "endpoints":
            for key, row in data["models"].items():
                for metric in ("margin", "accuracy", "catalog_valid", "greedy", "beam10", "sample10"):
                    stat = row.get(metric)
                    if stat is not None:
                        writer.writerow({"method": key, "metric": metric,
                                         **{k: stat.get(k) for k in fields[3:]}})
        elif data["kind"] == "steps":
            for curve in data["curves"]:
                for point in curve["points"]:
                    for metric in ("margin", "accuracy", "slate_mass", "greedy"):
                        writer.writerow({"method": curve["label"], "step": point["step"], "metric": metric,
                                         **{k: point[metric].get(k) for k in fields[3:]}})
        else:
            for curve in data["curves"]:
                for metric, points in curve["values"].items():
                    for step, value in points:
                        writer.writerow({"method": curve["label"], "step": step, "metric": metric, "mean": value})


def main():
    args = parse_args()
    data = {"endpoints": endpoints, "steps": checkpoints, "logs": logs}[args.mode](args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from paper_figures.drift_render import endpoint_figure, step_figure, log_figure
    files = {"endpoints": endpoint_figure, "steps": step_figure, "logs": log_figure}[args.mode](data, args.output_dir)
    data["command_arguments"] = vars(args)
    data["output_files"] = files
    write_values(data, args.output_dir)
    (args.output_dir / "drift_source_manifest.json").write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                                       default=str, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "caption.tex").write_text(captions(args.mode), encoding="utf-8")
    (args.output_dir / "plot_status.json").write_text(json.dumps({"completed": True, "kind": args.mode,
          "partial": bool(data["pending"]), "pending": data["pending"], "files": files}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.mode} figure: {args.output_dir}")
    if data["pending"]:
        print("PARTIAL: " + ", ".join(data["pending"]))


if __name__ == "__main__":
    try:
        main()
    except (EvidenceError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
