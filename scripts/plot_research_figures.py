#!/usr/bin/env python3
"""Generate two audited, horizontal paper figures from existing evaluations.

No GPU/model loading; no training/inference code is changed. Missing results can
be displayed explicitly with --allow_partial, never replaced by zero or demos.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
# Matplotlib may otherwise try to write into an unwritable home on clusters.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dehall-paper-matplotlib"))

from paper_figures.build import assemble, write_tables
from paper_figures.evidence import EvidenceError


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["movielens", "yelp", "amazon_book", "amazon_movie", "amazon_cd"])
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model", default="mistral", help="Directory prefix, not a model to load")
    parser.add_argument("--eval_root", type=Path, default=PROJECT / "../../evaluation_result/DeHall_LegacyNoise1")
    parser.add_argument("--train_root", type=Path, default=PROJECT / "../../save_model/DeHall_LegacyNoise1")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--calibration_json", type=Path, help="Optional override; defaults to verified _fixedpad_v2 then _fixedpad")
    parser.add_argument("--registry", type=Path, help="Optional JSON overrides for nonstandard experiment paths")
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--allow_partial", action="store_true", help="Label missing evaluations pending; invalid evidence still fails")
    parser.add_argument("--with_training", action="store_true", help="Also render raw training diagnostics if structured logs exist")
    parser.add_argument("--force", action="store_true", help="Replace this script's generated outputs in an existing output directory")
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap_samples must be at least 100")
    args.eval_root = args.eval_root.expanduser().resolve()
    args.train_root = args.train_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.force:
        parser.error("Output directory is not empty; choose another directory or explicitly pass --force")
    return args


def latex_snippet(data, output):
    # This snippet belongs next to the generated PDFs; graphicspath is explicit.
    scope = "observed-union catalog (diagnostic scope)" if data["catalog_scope"] == "observed_union" else data["catalog_scope"].replace("_", " ")
    return rf"""% Copy the two figure environments into the paper after setting the correct figure path.
% This fragment is NOT automatically inserted into the manuscript.
% The files are in: {output}
% Point estimates and 95% user-cluster intervals: figure_values.csv.
% Pending evidence: {len(data['missing'])} required metric/trajectory inputs.
\begin{{figure*}}[t]
  \centering
  \includegraphics[width=\textwidth]{{figures/{output.name}/research_problem.pdf}}
  \caption{{\textbf{{Preference gains do not ensure valid generation.}}
  All panels use {data['dataset'].replace('_', ' ')} {data['split']}, seed {data['seed']}.
  (a) Mean minimum reference-relative reward margin against every unchosen slate item,
  with the same SFT reference and reward scale for DPO and S-DPO; the reference's margin is zero by definition.
  (b) EOS-inclusive policy-ranking Accuracy versus catalog violation under greedy, unconstrained generation.
  (c) Mean absolute probability assigned to EOS-complete prompt-slate items, not length-normalized or renormalized over candidates.
  (d) First catalog-trie exit CDF with \emph{{all}} evaluation prompts in the denominator.
  These are checkpoint comparisons, not a training-time trajectory or a proof of causal mediation.
  Error bars are 95\% user-cluster intervals for prompt-weighted means at one training seed.
  Catalog membership is evaluated against the {scope}; slate support and catalog support are distinct.}}
  \label{{fig:catalog-support-drift}}
\end{{figure*}}

\begin{{figure*}}[t]
  \centering
  \includegraphics[width=\textwidth]{{figures/{output.name}/motivation.pdf}}
  \caption{{\textbf{{Complementary controls for ordering and support.}}
  The headers distinguish conditional candidate ordering, absolute sequence support, and local prefix legality.
  The cells report all available arms of a $2\times2\times2$ ablation: LPR, Dual Mass, and on-policy prefix loss.
  The columns are the compute-matched base, LPR only, Dual Mass only, and both sequence-level controls;
  the rows toggle on-policy prefix loss. Metrics are policy Accuracy, mean negative log slate mass,
  and strict catalog violation under {data['sample_label']} sample-10 generation.
  The SFT validation budget is a calibration reference, not a certificate of validation feasibility.
  Pending cells are missing measurements, not zero-valued outcomes. Colors are scaled separately within each metric;
  exact estimates and user-cluster intervals are provided in the companion table.
  The prefix diagram is schematic. This ablation tests complementarity; it does not assume each component improves every metric.
  All generation is unconstrained, and catalog claims retain the {scope}.}}
  \label{{fig:complementary-support-controls}}
\end{{figure*}}
"""


def main():
    args = parse_args()
    data, per_prompt, training = assemble(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from paper_figures.render import research_figure, motivation_figure, training_figures
    outputs = research_figure(data, args.output_dir) + motivation_figure(data, args.output_dir)
    if args.with_training:
        outputs += training_figures(training, args.output_dir)
    data["outputs"] = outputs
    data["command_arguments"] = vars(args)
    # Plotting may add diagnostic warnings while reading individual log series.
    data["training_diagnostics"] = {k: {f: v for f, v in t.items() if f != "records"} for k, t in training.items()}
    write_tables(data, per_prompt, args.output_dir)
    (args.output_dir / "figure_snippets.tex").write_text(latex_snippet(data, args.output_dir), encoding="utf-8")
    status = {"completed": True, "partial": bool(data["missing"]), "missing": data["missing"],
              "warnings": data["warnings"], "output_files": outputs}
    (args.output_dir / "plot_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Saved two figures to {args.output_dir}")
    print(f"Available evaluations: {len([r for r in data['models'].values() if r['accuracy']])}/12; "
          f"missing required inputs: {len(data['missing'])}")
    if data["missing"]:
        print("Preview only: pending cells remain explicit. Rerun after evaluation finishes.")
    if args.with_training and not any(t["records"] for t in training.values()):
        print("No matching structured training logs found; no training curves fabricated.")
    print("Check figure_values.csv, source_manifest.json, and plot_status.json.")


if __name__ == "__main__":
    try:
        main()
    except (EvidenceError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
