"""Vector-first scientific graphics. Numeric inputs come only from audited data."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

from .statistics import unconditional_exit_cdf

COLORS = {"sft": "#526878", "continued_sft": "#91A9BA", "dpo_k1": "#D28B27",
          "sdpo_k3": "#BC4B40", "dehall_legacy": "#328782"}
LABELS = {"sft": "SFT", "continued_sft": "Cont. SFT", "dpo_k1": "DPO", "sdpo_k3": "S-DPO"}
OLD = ["sft", "continued_sft", "dpo_k1", "sdpo_k3"]
SUFFIXES = ["compute_matched", "lpr_full_slate", "dual_mass_full_slate",
            "lpr_full_slate_dual_mass_full_slate"]
V2 = [f"{family}_v2_{suffix}" for family in ("sdpo", "dehall") for suffix in SUFFIXES]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 8.5, "axes.labelsize": 7.6, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .65,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#233343", "axes.labelcolor": "#233343",
        "xtick.color": "#4A5866", "ytick.color": "#4A5866",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "mathtext.fontset": "dejavusans"})


def _save(fig, output: Path, stem: str, *, pdf: bool = True):
    paths = []
    for ext in (["pdf"] if pdf else []) + ["svg", "png"]:
        path = output / f"{stem}.{ext}"
        fig.savefig(path, dpi=360, facecolor="white")
        paths.append(str(path))
    plt.close(fig)
    return paths


def _error(stat, scale=1):
    if stat.get("ci95_low") is None or stat.get("ci95_high") is None:
        return None
    return np.asarray([[max(0., stat["mean"] - stat["ci95_low"]) * scale],
                       [max(0., stat["ci95_high"] - stat["mean"]) * scale]])


def _empty(ax, message="Evaluation pending"):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes,
            fontsize=7, color="#7D8791")


def research_figure(data: dict, output: Path) -> list[str]:
    """Endpoint evidence, deliberately never presented as a training trajectory."""
    style()
    models = data["models"]
    fig, axes = plt.subplots(1, 4, figsize=(7.35, 3.23))
    fig.subplots_adjust(left=.078, right=.98, top=.72, bottom=.34, wspace=.69)
    fig.text(.04, .955, "Preference gains do not ensure valid generation", fontsize=11,
             weight="bold", va="top")
    fig.text(.04, .875, data["scope_label"] + "  |  checkpoint evaluation", fontsize=7.1,
             color="#65727D")

    ax = axes[0]
    ax.set_title("(a) Relative\npreference", loc="left", pad=9, weight="semibold")
    ax.axhline(0, color="#67747D", lw=.8, ls=(0, (3, 3)))
    for i, key in enumerate(["dpo_k1", "sdpo_k3"]):
        stat = models.get(key, {}).get("reward_margin")
        if stat is None:
            ax.text(i, .05, "pending", rotation=90, fontsize=6, ha="center")
            continue
        ax.errorbar(i, stat["mean"], yerr=_error(stat), fmt="o", ms=5.5,
                    color=COLORS[key], lw=1.2, capsize=3, zorder=3)
    ax.set_xticks([0, 1], ["DPO", "S-DPO"])
    ax.set_xlim(-.6, 1.6)
    ax.set_ylabel("Full-slate reward margin")
    ax.text(.03, .03, "SFT reference = 0", transform=ax.transAxes, fontsize=6.5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})
    ax.grid(axis="y", color="#E8ECF0", lw=.6)

    ax = axes[1]
    ax.set_title("(b) Ranking vs.\ncatalog validity", loc="left", pad=9, weight="semibold")
    any_points = False
    for key in OLD:
        row = models.get(key, {})
        a, v = row.get("accuracy"), row.get("greedy_cv")
        if a is None or v is None:
            continue
        any_points = True
        ax.errorbar(a["mean"] * 100, v["mean"] * 100,
                    xerr=_error(a, 100), yerr=_error(v, 100),
                    color=COLORS[key], fmt={"sft": "s", "continued_sft": "D",
                    "dpo_k1": "o", "sdpo_k3": "^"}[key],
                    capsize=2, lw=.8, ms=4.5, zorder=3)
    if not any_points:
        _empty(ax)
    ax.set_ylim(-7, 107)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Policy Accuracy (%)")
    ax.set_ylabel("Greedy violation (%)")
    ax.grid(color="#E8ECF0", lw=.6)

    ax = axes[2]
    ax.set_title("(c) Absolute\nslate support", loc="left", pad=9, weight="semibold")
    for i, key in enumerate(OLD):
        stat = models.get(key, {}).get("slate_mass")
        if stat is None:
            ax.text(3, i, "pending", color="#8A949D", fontsize=6.8)
            continue
        mean = stat["mean"] * 100
        ax.hlines(i, 0, mean, color=COLORS[key], lw=2.4, alpha=.45)
        ax.errorbar(mean, i, xerr=_error(stat, 100), fmt="o", color=COLORS[key],
                    ms=4.2, capsize=2, lw=.9, zorder=3)
        ax.text(min(mean + 3, 102), i - .22, f"{mean:.1f}",
                ha="right" if mean > 85 else "left", fontsize=6.5, color=COLORS[key])
    ax.set_xlim(0, 106)
    ax.set_ylim(3.65, -.65)
    ax.set_yticks(range(4), [LABELS[x] for x in OLD])
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(r"Mean $Z_S$ (%)")
    ax.grid(axis="x", color="#E8ECF0", lw=.6)

    ax = axes[3]
    ax.set_title("(d) First catalog\nexits", loc="left", pad=9, weight="semibold")
    right = 1
    plotted = False
    horizons = set()
    for key in OLD:
        row = models.get(key, {})
        exits = row.get("greedy_exits", [])
        if not exits:
            continue
        horizon = row["generation_horizon"]
        horizons.add(horizon)
        x, y = unconditional_exit_cdf(exits, horizon)
        positions = [r["exit_position"] + 1 for r in exits if r["exit_position"] is not None]
        right = max(right, max(positions, default=1))
        ax.step(x, y * 100, where="post", color=COLORS[key], lw=1.5,
                ls="--" if key == "continued_sft" else "-", zorder=3)
        plotted = True
    if not plotted:
        _empty(ax, "Generation rows pending")
    right = max(10, int(np.ceil(right / 5)) * 5)
    ax.set_xlim(0, right)
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Generated token")
    ax.set_ylabel("Cumulative exits (%)")
    ax.grid(color="#E8ECF0", lw=.6)

    handles = [Line2D([0], [0], color=COLORS[k], marker={"sft": "s", "continued_sft": "D",
                "dpo_k1": "o", "sdpo_k3": "^"}[k], ms=4, lw=1.2, label=LABELS[k]) for k in OLD]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .135), ncol=4,
               frameon=False, handlelength=1.7, columnspacing=1.6)
    fig.text(.04, .065, "95% user-cluster intervals; single training seed. "
             + "Slate mass is not catalog mass.", fontsize=6.5, color="#65727D")
    fig.text(.04, .023, "Exact item-string matching; CDF denominator = all prompts; "
             + (f"generation horizon {next(iter(horizons))} tokens." if len(horizons) == 1 else "see generation settings in the source manifest."),
             fontsize=6.5, color="#65727D")
    return _save(fig, output, "research_problem")


def _mechanism(ax, index: int):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if index == 0:
        ax.text(0, .98, "(a) Order the candidates", fontsize=9, weight="bold", va="top")
        ax.text(.5, .57, r"$\pi_\theta(y\mid x)=Z_S(x)\,q_\theta(y\mid x,S)$",
                fontsize=8.5, ha="center")
        ax.text(.5, .25, r"LPR: $-\log q_\theta(y^+\mid x,S)$", fontsize=8, ha="center")
        ax.text(.5, .02, r"Conditional ordering, $y\in S(x)$", fontsize=7,
                ha="center", color="#65727D")
    elif index == 1:
        ax.text(0, .98, "(b) Retain sequence support", fontsize=9, weight="bold", va="top")
        ax.text(.5, .57, r"$Z_S(x)=\sum_{y\in S(x)}\pi_\theta(y\mid x)$", fontsize=8.6, ha="center")
        ax.text(.5, .25, r"Dual mass: $\mathbb{E}_{x}[-\log Z_S(x)]\leq\epsilon$", fontsize=8.2, ha="center")
        ax.text(.5, .02, "Absolute mass of EOS-complete items", fontsize=7,
                ha="center", color="#65727D")
    else:
        ax.text(0, .98, "(c) Repair visited prefixes", fontsize=9, weight="bold", va="top")
        # Schematic only: no invented probabilities or empirical measurements.
        ax.plot([.12, .27], [.56, .56], color="#516879", lw=1.5)
        ax.scatter([.12, .27], [.56, .56], s=14, color="#516879", zorder=3)
        ax.plot([.27, .41], [.56, .73], color="#218D85", lw=1.3)
        ax.plot([.27, .41], [.56, .38], color="#BC4B40", lw=1.1, ls="--")
        ax.scatter([.41], [.73], s=15, color="#218D85", zorder=3)
        ax.scatter([.41], [.38], s=25, marker="x", color="#BC4B40", zorder=3)
        ax.text(.49, .70, "catalog-valid", color="#218D85", fontsize=7)
        ax.text(.49, .34, "invalid continuation", color="#BC4B40", fontsize=6.8)
        ax.text(.5, .03, r"On-policy: $-\log\sum_{v\in A(h)}\pi_\theta(v\mid h)$", fontsize=7.6, ha="center")


def motivation_figure(data: dict, output: Path) -> list[str]:
    style()
    fig = plt.figure(figsize=(7.35, 3.53))
    fig.text(.04, .96, "Complementary controls for ordering and support", fontsize=11,
             weight="bold", va="top")
    fig.text(.04, .885, data["scope_label"], fontsize=7.1, color="#65727D")
    grid = fig.add_gridspec(2, 3, left=.12, right=.985, top=.845, bottom=.245,
                           height_ratios=[1.05, 1.], hspace=.42, wspace=.22)
    keys = ["accuracy", "mass_nll", "sample_cv"]
    titles = ["Policy Accuracy (%) ↑", "Mean mass NLL (nats) ↓", "Sample-10 catalog violation (%) ↓"]
    scales = [100, 1, 100]
    colormaps = ["Blues", "YlOrBr", "Reds"]
    pending_count = sum(any(data["models"].get(key, {}).get(field) is None
                            for field in keys) for key in V2)
    for j in range(3):
        concept = fig.add_subplot(grid[0, j])
        _mechanism(concept, j)
        ax = fig.add_subplot(grid[1, j])
        matrix = np.full((2, 4), np.nan)
        for index, key in enumerate(V2):
            stat = data["models"].get(key, {}).get(keys[j])
            if stat is not None:
                matrix[index // 4, index % 4] = stat["mean"] * scales[j]
        finite = matrix[np.isfinite(matrix)]
        if j == 0:
            lo = max(0, (np.floor(finite.min() / 5) * 5 - 5)) if len(finite) else 0
            hi = min(100, (np.ceil(finite.max() / 5) * 5 + 5)) if len(finite) else 100
            norm = Normalize(lo, max(hi, lo + 1))
        elif j == 1:
            positive = finite[finite > 0]
            norm = LogNorm(max(min(positive.min(), .01), 1e-6),
                           max(positive.max(), 1)) if len(positive) else Normalize(0, 1)
        else:
            norm = Normalize(0, max(float(finite.max()) if len(finite) else 0, 3))
        cmap = plt.get_cmap(colormaps[j])
        for r in range(2):
            for c in range(4):
                value = matrix[r, c]
                missing = not np.isfinite(value)
                color = "#F1F3F5" if missing else cmap(.08 + .70 * float(norm(max(value, 1e-12))))
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor=color,
                                       edgecolor="white", lw=2))
                if missing:
                    label = "pending"
                elif j == 1:
                    label = f"{value:.3f}" if value < 1 else f"{value:.2f}"
                else:
                    label = f"{value:.2f}"
                dark = not missing and float(norm(max(value, 1e-12))) > .73
                ax.text(c, r, label, ha="center", va="center", fontsize=7.4 if not missing else 6.4,
                        color="white" if dark else ("#8B959F" if missing else "#223442"),
                        weight="semibold" if not missing else "normal")
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(1.5, -.5)
        ax.set_xticks(range(4), ["Base", "+LPR", "+Mass", "+Both"])
        ax.set_yticks([0, 1], ["No prefix\nloss", "+ on-policy\nprefix loss"] if j == 0 else ["", ""])
        ax.tick_params(length=0, pad=5)
        ax.set_title(titles[j], fontsize=7.4, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    budget = data.get("calibration_budget")
    budget_note = f"SFT calibration reference: ε = {budget:.5f} nats; not a claim of validation feasibility." if budget is not None else "Calibration file absent: no SFT budget is assumed."
    fig.text(.12, .149, budget_note, fontsize=6.5, color="#65727D")
    sample = data.get("sample_label", "decode metadata pending")
    fig.text(.12, .104, f"Generation: {sample}. Point estimates; 95% user-cluster intervals in the companion table.",
             fontsize=6.4, color="#65727D")
    fig.text(.12, .059, f"Schematic headers describe objectives; cells report {data['split']} outcomes. "
             + (f"{pending_count}/8 arms pending." if pending_count else "All eight arms shown."),
             fontsize=6.4, color="#65727D")
    return _save(fig, output, "motivation")


def training_figures(training: dict, output: Path):
    """Additional diagnostics, not substituted into the two endpoint figures."""
    from .training import series
    style()
    files = []
    groups = [
        ("baseline_training_diagnostics", ["dpo_k1", "sdpo_k3"],
         [("rewards/min_margin", "Training-set reward margin\n(different K; not a common-slate metric)"),
          ("displacement/chosen_ratio", "Chosen log-ratio vs. SFT"),
          ("logps/chosen", "Chosen total log-probability")]),
        ("v2_training_diagnostics", V2,
         [("loss/exact_slate_mass", "Slate mass NLL"),
          ("slate/current_weight", "Mass penalty coefficient"),
          ("rank/pessimistic_hr_at_1", "Within-slate HR@1 (training batches)"),
          ("support/hazard", "Measured on-policy prefix hazard")])]
    for stem, methods, metrics in groups:
        if not any(training.get(k, {}).get("records") for k in methods):
            continue
        fig, axes = plt.subplots(1, len(metrics), figsize=(9.8, 3.4), squeeze=False)
        fig.subplots_adjust(left=.065, right=.985, top=.77, bottom=.27, wspace=.42)
        fig.text(.05, .94, "Training diagnostics — raw logged values, no smoothing", fontsize=11, weight="bold")
        fig.text(.05, .86, "Training batches only; epochs use logged coordinates. No final-state interpolation.", fontsize=8)
        for ax, (metric, title) in zip(axes[0], metrics):
            plotted = False
            for index, key in enumerate(methods):
                rows = series(training.get(key, {}), metric, split="train", x="epoch")
                if not rows:
                    continue
                x, y = zip(*rows)
                if key in COLORS:
                    color, ls = COLORS[key], "-"
                else:
                    color = ["#526878", "#5C77B6", "#D28B27", "#218D85"][index % 4]
                    ls = "--" if key.startswith("sdpo") else "-"
                ax.plot(x, y, lw=.85, alpha=.8, color=color, ls=ls, label=key)
                plotted = True
            if not plotted:
                _empty(ax, "No measured log values")
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("Epoch")
            ax.grid(color="#E8ECF0", lw=.6)
        handles, labels = [], []
        for ax in axes[0]:
            h, l = ax.get_legend_handles_labels()
            for handle, label in zip(h, l):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
                   ncol=2, fontsize=6, frameon=False)
        files.extend(_save(fig, output, stem, pdf=False))
    return files
