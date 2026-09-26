"""Focused catalog-grounding figure and strictly measured temporal views."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .drift import METHODS
from .render import style, COLORS, _error, _save

SHORT = ["SFT", "Cont. SFT", "DPO", "S-DPO"]


def scope(data):
    label = {"movielens": "MovieLens", "yelp": "Yelp", "amazon_book": "Amazon Book",
             "amazon_movie": "Amazon Movie", "amazon_cd": "Amazon CD"}.get(data["dataset"], data["dataset"])
    n = f" · n={data['n_examples']:,}" if data.get("n_examples") else ""
    catalog = "observed-union catalog" if data.get("catalog_scope") == "observed_union" else str(data.get("catalog_scope", ""))
    return f"{label} · {data['split']} · seed {data['seed']}{n} · {catalog}"


def endpoint_figure(data, output):
    style()
    # Match iclr2027_conference.sty's actual 5.5-inch text width: no shrink-to-fit fonts.
    fig = plt.figure(figsize=(5.5, 3.10))
    grid = fig.add_gridspec(1, 3, left=.10, right=.985, bottom=.28, top=.73,
                           width_ratios=[.82, 1.19, 1.12], wspace=.44)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    fig.text(.04, .965, "Preference gains do not guarantee catalog grounding", fontsize=8.6,
             weight="bold", va="top")
    fig.text(.04, .904, scope(data), fontsize=6.1, color="#647482")
    a, b, c = axes
    for ax, title in zip(axes, ["(a) Relative\npreference", "(b) Ranking vs.\ncatalog validity", "(c) Violations\nacross decoders"]):
        ax.set_title(title, loc="left", fontsize=7.5, weight="semibold", pad=19)
    a.axhline(0, color="#8795A0", lw=.8, ls=(0, (3, 3)))
    for x, key in enumerate(["dpo_k1", "sdpo_k3"]):
        stat = data["models"][key]["margin"]
        a.errorbar(x, stat["mean"], yerr=_error(stat), fmt="o", color=COLORS[key],
                   ms=5.2, lw=1.1, capsize=3)
    a.set_xticks([0, 1], ["DPO\nK=1", "S-DPO\nK=3"])
    a.set_xlim(-.55, 1.55)
    a.set_ylabel("Full-slate reward margin", fontsize=7.0)
    a.text(.04, .04, "SFT reference = 0", transform=a.transAxes, fontsize=6.4,
           bbox=dict(facecolor="white", edgecolor="none", pad=1))
    a.grid(axis="y", color="#E8EDF0", lw=.6)

    for i, key in enumerate(METHODS):
        row = data["models"][key]
        col = COLORS[key]
        # These are different endpoints, not a temporal connector or difference estimand.
        for field, marker, shift, fill in [("accuracy", "o", -.12, "white"),
                                            ("catalog_valid", "s", .12, col)]:
            stat = row[field]
            x = stat["mean"] * 100
            b.errorbar(x, i + shift, xerr=_error(stat, 100), fmt=marker, mfc=fill, mec=col,
                       color=col, ms=4.5, lw=.8, capsize=2, zorder=3)
            # The numeric labels distinguish the two readouts at publication scale.
            xtext = x - 1 if field == "accuracy" else x + (3 if x < 85 else -3)
            b.text(xtext, i + shift - .20 if field == "accuracy" else i + shift + .32,
                   f"{x:.1f}", color=col, fontsize=6.0,
                   ha="right" if field == "accuracy" or x > 85 else "left")
    b.set_xlim(0, 110)
    b.set_ylim(3.65, -.62)
    b.set_yticks(range(4), SHORT)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("Rate (%)")
    b.grid(axis="x", color="#E8EDF0", lw=.6)
    b.legend(handles=[Line2D([], [], marker="o", mfc="white", mec="#455868", ls="none", label="Policy Accuracy"),
                      Line2D([], [], marker="s", color="#455868", ls="none", label="Catalog-valid")],
             loc="lower center", bbox_to_anchor=(.50, 1.005), ncol=2, frameon=False,
             fontsize=5.6, columnspacing=.3, handletextpad=.2, borderaxespad=0, markerscale=.65)

    for j, mode in enumerate(["greedy", "beam10", "sample10"]):
        for i, key in enumerate(METHODS):
            stat = data["models"][key].get(mode)
            if stat is None:
                continue
            c.errorbar(j + (i - 1.5) * .085, stat["mean"] * 100, yerr=_error(stat, 100),
                       fmt=["s", "D", "o", "^"][i], ms=4.2, color=COLORS[key],
                       capsize=2, lw=.8, zorder=3)
    c.set_xlim(-.38, 2.38)
    c.set_ylim(-5, 105)
    c.set_xticks([0, 1, 2], ["Greedy", "Beam\n10", "Sample\n10"], fontsize=6.6)
    c.set_ylabel("Catalog violation (%)", fontsize=7.0)
    c.set_yticks([0, 50, 100])
    c.grid(axis="y", color="#E8EDF0", lw=.6)
    c.text(.5, 1.025, "Per-output fraction", transform=c.transAxes,
           ha="center", fontsize=6.0, color="#647482")

    fig.legend(handles=[Line2D([], [], color=COLORS[k], lw=2.5, label=data["models"][k]["label"])
                        for k in METHODS], loc="lower center", bbox_to_anchor=(.5, .10), ncol=4,
               frameon=False, fontsize=6.3, handlelength=1.3, columnspacing=1.)
    fig.text(.04, .052, "Checkpoint comparisons. 95% user-cluster intervals; single training seed.",
             fontsize=6.1, color="#647482")
    d = data["sample_parameters"]
    fig.text(.04, .013, f"Unconstrained decoding; strict membership. Sample-10: T={d.get('temperature', '?')}, "
             f"top-p={d.get('top_p', '?')}." + (" Some decoder results pending." if data["pending"] else ""),
             fontsize=6.1, color="#647482")
    return _save(fig, Path(output), "catalog_support_drift_endpoints")


def _curve_style(index, curve):
    key = "dpo_k1" if curve.get("training_k") == 1 else "sdpo_k3"
    return COLORS[key], ["o", "^", "s", "D"][index % 4]


def step_figure(data, output):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 3.05), sharex=True)
    fig.subplots_adjust(left=.085, right=.98, top=.74, bottom=.31, wspace=.52)
    fig.text(.04, .96, "Catalog-grounding trajectories during preference optimization",
             fontsize=8.1, weight="bold", va="top")
    fig.text(.04, .898, scope(data), fontsize=6.0, color="#647482")
    fields = [("margin", 1, "(a) Relative\npreference", "Full-slate reward margin"),
              ("slate_mass", 100, "(b) Valid-subset\nsupport", r"Mean slate mass $Z_S$ (%)"),
              ("greedy", 100, "(c) Free-generation\nfailure", "Greedy catalog violation (%)")]
    for ax, (field, scale, title, ylabel) in zip(axes, fields):
        for i, curve in enumerate(data["curves"]):
            col, marker = _curve_style(i, curve)
            points = curve["points"]
            xs = [p["step"] for p in points]
            ys = [p[field]["mean"] * scale for p in points]
            ax.plot(xs, ys, color=col, lw=1.2, marker=marker, ms=4, label=curve["label"])
            for x, p in zip(xs, points):
                ax.errorbar(x, p[field]["mean"] * scale, yerr=_error(p[field], scale),
                            fmt="none", color=col, lw=.65, capsize=2, alpha=.7)
        ax.set_title(title, fontsize=8, loc="left", pad=10, weight="semibold")
        ax.set_xlabel("Optimizer step")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, steps=[1, 2, 5, 10]))
        ax.set_ylabel(ylabel, fontsize=7.2)
        ax.grid(color="#E8EDF0", lw=.6)
        if scale == 100:
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 50, 100])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .11), frameon=False, ncol=len(labels))
    fig.text(.04, .057, "Step 0 = measured SFT. Markers = real checkpoints; no fitted trajectory.",
             fontsize=6.3, color="#647482")
    fig.text(.04, .018, "Fixed validation and decoder; slate mass is not whole-catalog mass."
             + (" Partial." if data["pending"] else ""),
             fontsize=6.3, color="#647482")
    return _save(fig, Path(output), "catalog_support_drift_steps")


def log_figure(data, output):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 3.05))
    fig.subplots_adjust(left=.085, right=.98, top=.74, bottom=.31, wspace=.51)
    fig.text(.04, .96, "Training-log diagnostics (not free-generation risk)",
             fontsize=8.6, weight="bold", va="top")
    fig.text(.04, .898, "Validation logs · real optimizer steps · no smoothing", fontsize=6.0, color="#647482")
    fields = [("rewards/min_margin", 1, "(a) Relative\npreference", "Logged margin (training K)"),
              ("displacement/chosen_ratio", 1, "(b) Chosen-item\nlikelihood", "Chosen log-ratio vs. SFT"),
              ("support/hazard", 100, "(c) Chosen-prefix\ndiagnostic", "Teacher-forced hazard (%)")]
    for ax, (field, scale, title, ylabel) in zip(axes, fields):
        present = False
        for i, curve in enumerate(data["curves"]):
            points = curve["values"][field]
            if not points:
                continue
            color, marker = _curve_style(i, curve)
            ax.plot([x for x, _ in points], [y * scale for _, y in points], color=color,
                    lw=1.1, marker=marker, ms=3.5, label=curve["label"])
            present = True
        if not present:
            ax.text(.5, .5, "Not recorded", transform=ax.transAxes, ha="center", color="#8795A0")
        ax.set_title(title, loc="left", fontsize=7.9, pad=10, weight="semibold")
        ax.set_xlabel("Optimizer step")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, steps=[1, 2, 5, 10]))
        ax.set_ylabel(ylabel, fontsize=7.2)
        ax.grid(color="#E8EDF0", lw=.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .11), frameon=False, ncol=max(1, len(labels)))
    fig.text(.04, .057, "Logged margins use different K: their absolute values are not comparable.",
             fontsize=6.3, color="#647482")
    fig.text(.04, .018, "Chosen likelihood / prefix hazard do not measure free-generation risk.",
             fontsize=6.3, color="#647482")
    return _save(fig, Path(output), "catalog_drift_log_diagnostics")
