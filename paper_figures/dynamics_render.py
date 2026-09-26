"""Paper-width dynamics figures from audited measurements, without interpolation.

These renderers deliberately do not discover results, manufacture baselines, or
impute absent measurements.  Evidence selection and compatibility checks belong
to the calling evidence builder.  Every plotted value comes from ``data``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, ScalarFormatter
import numpy as np

from .render import _save, style


_INK = "#263745"
_MUTED = "#626F79"
_GRID = "#E7EBEE"
_METHOD_COLORS = ("#BD792A", "#A84D49", "#3D8390", "#776695")
_ARM_COLORS = ("#617888", "#477FAD", "#C08B32", "#328A79")
_MARKERS = ("o", "^", "D", "v")
_WIDTH = 5.5


def _paper_style() -> None:
    style()
    # Minimum seven-point text at final, unscaled ICLR paper width.
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.titleweight": "semibold", "axes.titlepad": 7,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelpad": 3, "lines.solid_capstyle": "round",
        "savefig.bbox": None,
    })


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _measured(stat: Any) -> bool:
    return isinstance(stat, dict) and _finite(stat.get("mean"))


def _interval(stat: dict, scale: float = 1.) -> tuple[float, float] | None:
    low, high = stat.get("ci95_low"), stat.get("ci95_high")
    if not (_finite(low) and _finite(high)):
        return None
    # Percentile-bootstrap intervals need not contain the point estimate.  Draw
    # their actual endpoints independently rather than changing their coverage.
    if float(low) > float(high):
        raise ValueError("A confidence interval must have ordered endpoints")
    return float(low) * scale, float(high) * scale


def _point(ax, x: float, stat: dict, *, color: str, marker: str = "o",
           scale: float = 1., size: float = 3.8, filled: bool = True,
           zorder: int = 4) -> None:
    interval = _interval(stat, scale)
    if interval is not None:
        low, high = interval
        ax.vlines(x, low, high, color=color, linewidth=.65, zorder=zorder - 1)
        # Marker sizes are in points, so caps retain a constant visual width on
        # linear and logarithmic axes and are independent of x-axis units.
        ax.plot([x, x], [low, high], color=color, marker="_", ms=3.4,
                mew=.65, linestyle="none", zorder=zorder - 1)
    ax.plot(x, float(stat["mean"]) * scale, marker=marker, color=color,
            mfc=color if filled else "white", mec=color, mew=.85, ms=size,
            linestyle="none", zorder=zorder)


def _empty(ax, text: str = "Not evaluated") -> None:
    ax.text(.5, .5, text, ha="center", va="center", transform=ax.transAxes,
            fontsize=7, color=_MUTED, linespacing=1.35)


def _axes(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=_GRID, linewidth=.55, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(formatter)


def _metadata(data: dict, *, logs: bool = False) -> str:
    dataset = str(data.get("dataset", "Dataset unspecified"))
    names = {"movielens": "MovieLens", "movie_lens": "MovieLens", "yelp": "Yelp",
             "amazon_book": "Amazon Book", "amazon_movie": "Amazon Movie",
             "amazon_cd": "Amazon CD",
             "amazon_cds": "Amazon CDs", "cds": "Amazon CDs",
             "amazon_books": "Amazon Books", "books": "Amazon Books",
             "amazon_music": "Amazon Music", "music": "Amazon Music"}
    items = [names.get(dataset.lower(), dataset)]
    split = data.get("split")
    if split:
        items.append(str(split).replace("_", " "))
    elif logs:
        items.append("training / validation logs")
    if data.get("seed") is not None:
        items.append(f"seed {data['seed']}")
    if data.get("n_examples") is not None:
        items.append(f"n = {data['n_examples']:,}")
    return "  |  ".join(items)


def _catalog_note(data: dict) -> str:
    scope = str(data.get("catalog_scope") or "unspecified").replace("_", " ")
    if "observed" in scope.lower() and "union" in scope.lower():
        return "Observed-union diagnostic catalog; slate mass is not catalog mass."
    return f"Catalog scope: {scope}; slate mass is not catalog mass."


def _header(fig, title: str, data: dict, *, logs: bool = False) -> None:
    fig.text(.035, .976, title, va="top", fontsize=9, weight="bold", color=_INK)
    fig.text(.035, .904, _metadata(data, logs=logs), va="top", fontsize=7,
             color=_MUTED)


def _footer(fig, lines: list[str], *, top: float = .125, spacing: float = .045) -> None:
    for index, line in enumerate(lines):
        fig.text(.035, top - index * spacing, line, fontsize=7, color=_MUTED,
                 va="top")


def _save_figure(fig, output: Path, stem: str) -> list[str]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    return _save(fig, output, stem)


def research_figure(data: dict, output: Path) -> list[str]:
    """Four comparable, measured checkpoint trajectories on real optimizer steps."""
    _paper_style()
    curves = data.get("curves", [])
    fig, axes = plt.subplots(1, 4, figsize=(_WIDTH, 3.35), sharex=True)
    fig.subplots_adjust(left=.088, right=.986, top=.77, bottom=.39, wspace=.66)
    _header(fig, "Preference, support, and validity during training", data)
    specs = [
        ("margin", "(a) Relative\npreference", "Full-slate reward margin", 1.),
        ("accuracy", "(b) Candidate\nranking", "Policy Accuracy (%)", 100.),
        ("slate_mass", "(c) Absolute\nslate support", r"Mean $Z_S$ (%)", 100.),
        ("greedy", "(d) Catalog\nvalidity", "Greedy violation (%)", 100.),
    ]
    all_steps = sorted({float(p["step"]) for c in curves for p in c.get("points", [])
                        if _finite(p.get("step"))})
    for ax, (metric, title, ylabel, scale) in zip(axes, specs):
        _axes(ax, title, ylabel)
        drawn = False
        baseline = None
        for index, curve in enumerate(curves):
            points = sorted((p for p in curve.get("points", []) if _finite(p.get("step"))),
                            key=lambda p: float(p["step"]))
            color = _METHOD_COLORS[index % len(_METHOD_COLORS)]
            marker = _MARKERS[index % len(_MARKERS)]
            x = [float(p["step"]) for p in points]
            # NaNs break the path where an actual planned metric is unavailable.
            y = [float(p[metric]["mean"]) * scale if _measured(p.get(metric))
                 else np.nan for p in points]
            ax.plot(x, y, color=color, lw=1., zorder=2)
            for point in points:
                stat = point.get(metric)
                if not _measured(stat):
                    continue
                drawn = True
                if float(point["step"]) == 0:
                    if baseline is None:
                        baseline = stat
                    continue
                _point(ax, float(point["step"]), stat, color=color, marker=marker,
                       scale=scale)
        if baseline is not None:
            _point(ax, 0, baseline, color=_INK, marker="s", scale=scale,
                   size=3.7, zorder=6)
        if not drawn:
            _empty(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, min_n_ticks=2))
        if all_steps:
            lo, hi = min(all_steps), max(all_steps)
            pad = max((hi - lo) * .055, .5)
            ax.set_xlim(lo - pad, hi + pad)
        if metric in ("accuracy", "slate_mass", "greedy") and drawn:
            low, high = ax.get_ylim()
            ax.set_ylim(max(-2., low), min(102., high))
    fig.text(.535, .285, "Optimizer step", ha="center", fontsize=7)
    handles = [Line2D([0], [0], color=_METHOD_COLORS[i % len(_METHOD_COLORS)],
                      marker=_MARKERS[i % len(_MARKERS)], markersize=3.8, lw=1.,
                      label=str(c.get("label", f"Run {i + 1}")))
               for i, c in enumerate(curves)]
    if any(float(p.get("step", -1)) == 0 for c in curves for p in c.get("points", [])
           if _finite(p.get("step"))):
        handles.append(Line2D([0], [0], color=_INK, marker="s", ms=3.7, lw=0,
                              label="SFT (step 0)"))
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .192),
                   ncol=min(len(handles), 3), frameon=False, handlelength=1.4,
                   columnspacing=1.15, handletextpad=.5)
    pending = " Partial trajectory; missing checkpoints are not evaluated." if data.get("pending") else ""
    _footer(fig, ["95% user-cluster intervals; one training seed. SFT margin at step 0 = reference identity.",
                  _catalog_note(data),
                  "Measured checkpoint values; no smoothing." + pending], top=.139, spacing=.044)
    return _save_figure(fig, output, "research_problem_training")


def _arm_axes(ax, rows: list[dict]) -> None:
    labels = [str(row.get("label", row.get("key", f"Arm {i + 1}")))
              for i, row in enumerate(rows)]
    ax.set_xticks(range(len(rows)), labels, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-.55, max(len(rows) - .45, .55))


def _missing_arm(ax, x: float, label: str = "Not evaluated") -> None:
    ax.text(x, .10, label, transform=ax.get_xaxis_transform(), rotation=90,
            ha="center", va="bottom", fontsize=7, color=_MUTED)


def _batches(rows: list[dict]) -> str:
    batches = sorted({int(row["batch"]) for row in rows if _finite(row.get("batch"))})
    return "/".join(str(x) for x in batches) if batches else "unspecified"


def _positive_intervals(stats: list[dict]) -> bool:
    """Use a log axis only when every displayed estimate and CI is positive."""
    return bool(stats) and all(
        _measured(stat) and all(_finite(stat.get(key)) and float(stat[key]) > 0
                                for key in ("mean", "ci95_low", "ci95_high"))
        for stat in stats)


def _support_scale(ax, *, logarithmic: bool, scale_label: bool = True) -> None:
    if logarithmic:
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        # Decades suffice for the multi-decade mass panel; include half-decades
        # for narrower violation ranges so differences below 1% remain legible.
        subs = (1.,) if math.log10(high / low) >= 2.5 else (1., 5.)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs, numticks=7))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2., 3., 4., 6., 7., 8., 9.)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.tick_params(axis="y", which="minor", length=1.4, width=.45)
    if scale_label:
        ax.text(.98, .98, "log scale" if logarithmic else "linear scale",
                ha="right", va="top", transform=ax.transAxes, fontsize=7, color=_MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": .5})


def motivation_figure(data: dict, output: Path) -> list[str]:
    """Matched support controls and an explicitly separate ranking-weight sweep."""
    _paper_style()
    rows = data.get("ablations", [])
    sweep = sorted((r for r in data.get("sweep", []) if _finite(r.get("lambda_rank"))),
                   key=lambda r: float(r["lambda_rank"]))
    fig, axes = plt.subplots(1, 3, figsize=(_WIDTH, 3.65))
    fig.subplots_adjust(left=.086, right=.99, top=.77, bottom=.405, wspace=.57)
    _header(fig, "Support controls and ranking trade-offs", data)

    ax = axes[0]
    _axes(ax, "(a) Matched controls:\nslate support", r"Mean $-\log Z_S$ (nats)")
    _arm_axes(ax, rows)
    any_mass = False
    for index, row in enumerate(rows):
        if _measured(row.get("mass_nll")):
            _point(ax, index, row["mass_nll"], color=_ARM_COLORS[index % len(_ARM_COLORS)],
                   size=4.4)
            any_mass = True
        else:
            _missing_arm(ax, index)
    budget = data.get("budget_nats")
    if _finite(budget):
        budget = float(budget)
        ax.axhline(budget, color=_MUTED, lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.annotate(rf"$\epsilon_{{\mathrm{{SFT}}}} = {budget:.2g}$", xy=(.015, budget),
                    xycoords=ax.get_yaxis_transform(), xytext=(0, 4),
                    textcoords="offset points", fontsize=7, color=_MUTED,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": .6})
    if not rows:
        _empty(ax, "Matched controls\nnot evaluated")
    mass_stats = [r["mass_nll"] for r in rows if _measured(r.get("mass_nll"))]
    log_mass = _positive_intervals(mass_stats) and _finite(budget) and float(budget) > 0
    _support_scale(ax, logarithmic=log_mass, scale_label=bool(rows))
    if log_mass:
        low, high = ax.get_ylim()
        ax.set_ylim(low / 1.25, high * 1.3)
    elif any_mass or _finite(budget):
        low, high = ax.get_ylim()
        ax.set_ylim(min(0., low), high + (high - low) * .17)

    ax = axes[1]
    _axes(ax, "(b) Matched controls:\ncatalog validity", "Strict catalog violation (%)")
    _arm_axes(ax, rows)
    any_generation = False
    for index, row in enumerate(rows):
        color = _ARM_COLORS[index % len(_ARM_COLORS)]
        has_greedy, has_sample = _measured(row.get("greedy")), _measured(row.get("sample10"))
        for field, offset, filled in (("greedy", -.13, False), ("sample10", .13, True)):
            if _measured(row.get(field)):
                _point(ax, index + offset, row[field], color=color, scale=100.,
                       filled=filled, size=4.1)
                any_generation = True
        if not has_greedy and not has_sample:
            _missing_arm(ax, index)
        elif not has_greedy:
            _missing_arm(ax, index - .18, "Greedy: Not evaluated")
        elif not has_sample:
            _missing_arm(ax, index + .18, "Sample-10: Not evaluated")
    if not rows:
        _empty(ax, "Matched controls\nnot evaluated")
    generation_stats = [r[field] for r in rows for field in ("greedy", "sample10")
                        if _measured(r.get(field))]
    log_generation = _positive_intervals(generation_stats)
    _support_scale(ax, logarithmic=log_generation, scale_label=bool(rows))
    if log_generation:
        low, high = ax.get_ylim()
        ax.set_ylim(low / 1.15, min(105., high * 1.25))
    elif any_generation:
        low, high = ax.get_ylim()
        ax.set_ylim(min(0., low), min(102., max(1., high)))

    ax = axes[2]
    _axes(ax, "(c) Separate sweep:\nranking weight", "Policy Accuracy (%)")
    measured_sweep = [r for r in sweep if _measured(r.get("accuracy"))]
    selected = float(data.get("highlight_lambda", .03))
    if measured_sweep:
        x = [float(r["lambda_rank"]) for r in sweep]
        y = [float(r["accuracy"]["mean"]) * 100 if _measured(r.get("accuracy"))
             else np.nan for r in sweep]
        ax.plot(x, y, color="#477FAD", lw=.9, zorder=2)
        for index, row in enumerate(measured_sweep):
            weight = float(row["lambda_rank"])
            highlighted = math.isclose(weight, selected, rel_tol=0, abs_tol=1e-9)
            _point(ax, weight, row["accuracy"], color="#477FAD",
                   marker="D" if highlighted else "o", scale=100.,
                   size=6.1 if highlighted else 3.7)
            last = index == len(measured_sweep) - 1 and len(measured_sweep) > 1
            ax.annotate(f"{float(row['accuracy']['mean']) * 100:.2f}",
                        xy=(weight, float(row["accuracy"]["mean"]) * 100),
                        xytext=(-7, -9) if last else (7, 7),
                        textcoords="offset points", ha="right" if last else "left",
                        va="top" if last else "bottom", fontsize=7, color="#477FAD",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92, "pad": .4})
        for row in sweep:
            if not _measured(row.get("accuracy")):
                _missing_arm(ax, float(row["lambda_rank"]))
        low, high = ax.get_ylim()
        ax.set_ylim(max(-2., low), min(102., high))
    else:
        _empty(ax, "Ranking sweep\nnot evaluated")
    ticks = sorted({float(r["lambda_rank"]) for r in sweep})
    if ticks:
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        pad = max((max(ticks) - min(ticks)) * .15, .003)
        ax.set_xlim(min(ticks) - pad, max(ticks) + pad)
    ax.set_xlabel(r"Ranking weight $\lambda_{\mathrm{rank}}$")
    handles = [Line2D([0], [0], color=_INK, marker="o", mfc="white", mec=_INK,
                      ms=4.1, lw=0, label="Greedy"),
               Line2D([0], [0], color=_INK, marker="o", mfc=_INK, mec=_INK,
                      ms=4.1, lw=0, label="Sample-10")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.49, .213),
               ncol=2, frameon=False, handlelength=1., columnspacing=1.5,
               handletextpad=.45)
    selection_exists = any(math.isclose(float(r["lambda_rank"]), selected,
                                       rel_tol=0, abs_tol=1e-9) for r in measured_sweep)
    selection_note = (f"Highlighted λ = {selected:g}: validation-selected." if selection_exists
                      else f"Selected λ = {selected:g}: not evaluated.")
    _footer(fig, [
        f"Controls: batch {_batches(rows)}; separate λ sweep: batch {_batches(sweep)}. {selection_note}",
        "Validation selection; one training seed; 95% user-cluster intervals. Budget is a threshold.",
        _catalog_note(data),
    ], top=.164, spacing=.044)
    return _save_figure(fig, output, "method_motivation_training")


def _logged_points(values: Any) -> list[tuple[float, float]]:
    points = []
    for value in values or []:
        if isinstance(value, (list, tuple)) and len(value) >= 2 and _finite(value[0]) and _finite(value[1]):
            points.append((float(value[0]), float(value[1])))
    # Keep same-step entries: they are real log records, not replicate estimates.
    return sorted(points, key=lambda p: p[0])


def _method(curve: dict) -> str | None:
    k = curve.get("training_k")
    if k == 1:
        return "dpo"
    if k is not None:
        return "sdpo"
    label = str(curve.get("label", "")).lower()
    if any(x in label for x in ("s-dpo", "sdpo", "s_dpo")):
        return "sdpo"
    return "dpo" if "dpo" in label else None


def _log_series(ax, points: list[tuple[float, float]], *, color: str, validation: bool) -> bool:
    if not points:
        return False
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=1.05 if validation else .6,
            alpha=1. if validation else .35, linestyle="-" if validation else "--",
            marker="o" if validation else ".", ms=3.2 if validation else 1.8,
            mew=.4, zorder=3 if validation else 2)
    return True


def log_figure(data: dict, output: Path) -> list[str]:
    """Raw per-method loss/reward logs; not a substitute for checkpoint evaluation."""
    _paper_style()
    curves = data.get("curves", [])
    grouped = {name: [c for c in curves if _method(c) == name] for name in ("dpo", "sdpo")}
    fig, axes = plt.subplots(1, 4, figsize=(_WIDTH, 3.35), sharex=True)
    fig.subplots_adjust(left=.085, right=.987, top=.77, bottom=.39, wspace=.66)
    _header(fig, "Training-log diagnostics", data, logs=True)
    all_steps = []
    for i, method in enumerate(("dpo", "sdpo")):
        group = grouped[method]
        label = "DPO" if method == "dpo" else "S-DPO"
        ks = sorted({c["training_k"] for c in group if c.get("training_k") is not None})
        suffix = f" (K={','.join(str(k) for k in ks)})" if ks else ""
        loss_ax, reward_ax = axes[i], axes[i + 2]
        _axes(loss_ax, f"({'ab'[i]}) {label}{suffix}\nobjective", "Logged loss")
        _axes(reward_ax, f"({'cd'[i]}) {label}{suffix}\nsequence rewards", "Reference-relative reward")
        found_loss = found_reward = found_eval_loss = found_eval_reward = False
        for curve in group:
            values = curve.get("values", {})
            for split in ("train", "eval"):
                validation = split == "eval"
                loss = _logged_points(values.get(f"loss_{split}"))
                found_loss |= _log_series(loss_ax, loss, color=_INK, validation=validation)
                found_eval_loss |= bool(loss) and validation
                all_steps.extend(p[0] for p in loss)
                for reward, color in (("chosen", "#477FAD"), ("rejected", "#B97439")):
                    points = _logged_points(values.get(f"{reward}_{split}"))
                    found_reward |= _log_series(reward_ax, points, color=color, validation=validation)
                    found_eval_reward |= bool(points) and validation
                    all_steps.extend(p[0] for p in points)
        for ax, found, evaluated in ((loss_ax, found_loss, found_eval_loss),
                                     (reward_ax, found_reward, found_eval_reward)):
            if not found:
                _empty(ax, "Not logged")
            elif not evaluated:
                ax.text(.02, .98, "Validation not logged", transform=ax.transAxes,
                        va="top", fontsize=7, color=_MUTED)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, min_n_ticks=2))
    if all_steps:
        lo, hi = min(all_steps), max(all_steps)
        pad = max((hi - lo) * .055, .5)
        axes[0].set_xlim(lo - pad, hi + pad)
    fig.text(.535, .285, "Optimizer step", ha="center", fontsize=7)
    handles = [Line2D([0], [0], color="#477FAD", lw=1.1, label="Chosen"),
               Line2D([0], [0], color="#B97439", lw=1.1, label="Rejected"),
               Line2D([0], [0], color=_INK, lw=.6, ls="--", alpha=.35, marker=".", ms=2,
                      label="Train"),
               Line2D([0], [0], color=_INK, lw=1.05, marker="o", ms=3.2,
                      label="Validation")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .192),
               ncol=4, frameon=False, handlelength=1.7, columnspacing=1.15,
               handletextpad=.45)
    _footer(fig, [
        "Raw logged points; no smoothing. Loss scales differ with K and are not directly comparable.",
        "Teacher-forced rewards do not measure slate mass or free-generation catalog validity.",
        "Training and validation remain separate; absent series are not plotted as zero.",
    ], top=.139, spacing=.044)
    return _save_figure(fig, output, "training_log_diagnostics")
