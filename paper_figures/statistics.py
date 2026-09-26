"""Transparent prompt-weighted estimates with user-cluster uncertainty."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def cluster_mean(values: Sequence[float], users: Sequence[str], *,
                 repetitions: int = 10000, seed: int = 1958) -> dict:
    """Resample users; retain all their prompts. Do not weight each user equally.

    The estimand is the mean over prompts. Each bootstrap draw is a ratio of
    cluster sums to cluster sizes, not a mean of user means. Shared sorted user
    order and seed produce shared resamples across compatible metrics.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or len(x) != len(users):
        raise ValueError("Expected nonempty, equally sized values and user IDs")
    if not np.isfinite(x).all() or any(u is None or str(u) == "" for u in users):
        raise ValueError("Nonfinite values or missing user IDs are not valid evidence")
    labels, index = np.unique(np.asarray(users, dtype=str), return_inverse=True)
    counts = np.bincount(index).astype(float)
    sums = np.bincount(index, weights=x)
    result = {"mean": float(x.mean()), "n_examples": len(x),
              "n_clusters": len(labels), "bootstrap_samples": repetitions,
              "method": "prompt-weighted nonparametric user-cluster bootstrap"}
    if repetitions < 100 or len(labels) < 2:
        result.update(ci95_low=None, ci95_high=None)
        return result
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, repetitions, 256):
        draw = rng.integers(0, len(labels), (min(256, repetitions - start), len(labels)))
        boot.extend(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    result.update(ci95_low=float(lo), ci95_high=float(hi))
    return result


def unconditional_exit_cdf(rows: list[dict], horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows contain zero-based exit_position or None; denominator ALL prompts."""
    if not rows or horizon < 1:
        raise ValueError("Need all prompt rows and a positive generation horizon")
    exits = []
    for row in rows:
        position = row["exit_position"]
        if position is not None:
            if isinstance(position, bool) or int(position) != position or not 0 <= position < horizon:
                raise ValueError(f"Invalid zero-based first-exit position: {position}")
            exits.append(int(position) + 1)
    positions = np.arange(0, horizon + 1)
    counts = np.bincount(exits, minlength=horizon + 1)
    return positions, np.cumsum(counts) / len(rows)


def estimate_label(value: dict | None, scale: float = 1., decimals: int = 2) -> str:
    if value is None:
        return "pending"
    x = float(value["mean"]) * scale
    if not math.isfinite(x):
        raise ValueError("Nonfinite summary")
    return f"{x:.{decimals}f}"
