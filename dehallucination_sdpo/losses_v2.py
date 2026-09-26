"""Distribution-aware slate losses for the independent DeHall-SDPO v2 path.

The v1 losses remain in :mod:`dehallucination_sdpo.losses`.  This module keeps
the v2 mathematics small and directly testable:

* raw-policy, one-positive listwise ranking inside a response slate;
* exact probability mass assigned to the complete, EOS-terminated slate;
* projected ascent for the scalar mass-constraint dual variable.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch


MASS_LOG_TOLERANCE = 1e-5


def _validate_scores(
    scores: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("scores must have shape [batch, at_least_two_responses]")
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    if mask.shape != scores.shape or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with the same shape as scores")
    if not bool(mask[:, 0].all()):
        raise ValueError("the selected response in column zero must be valid")
    if bool((mask.sum(dim=1) < 2).any()):
        raise ValueError("every row needs at least two valid response events")
    if not bool(torch.isfinite(scores[mask]).all()):
        raise ValueError("valid scores contain NaN or infinity")
    return scores, mask


def _masked_scores(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores, mask = _validate_scores(scores, mask)
    return scores.masked_fill(~mask, float("-inf")), mask


def policy_listwise_loss(
    scores: torch.Tensor,
    temperature: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return one-positive Plackett--Luce/ListNet loss per example.

    ``scores[:, 0]`` is the selected item.  Scores are raw response sequence
    log-probabilities, including EOS and without length normalization.
    """

    scores, mask = _masked_scores(scores, mask)
    if not math.isfinite(float(temperature)) or float(temperature) <= 0:
        raise ValueError("temperature must be finite and positive")
    # Center before the FP32 cast.  Besides being the closed-form LPR loss,
    # this preserves score gaps for FP64 test/analysis inputs under huge common
    # shifts and avoids exponentiating absolute sequence log-probabilities.
    centered = (scores - scores[:, :1]).float() / float(temperature)
    centered = centered.masked_fill(~mask, float("-inf"))
    return torch.logsumexp(centered, dim=1)


def exact_slate_mass_loss(
    scores: torch.Tensor,
    *,
    positive_tolerance: float = MASS_LOG_TOLERANCE,
    mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(-log Z, log Z)`` for mutually exclusive complete responses.

    If every row contains unique, complete EOS-terminated response events,
    ``Z=sum_j exp(score_j)`` cannot exceed one.  A material positive ``log Z``
    therefore indicates duplicated/truncated responses, stochastic scoring
    across candidates, or a sequence-scoring bug and is rejected.
    """

    scores, _ = _masked_scores(scores, mask)
    scores = scores.float()
    tolerance = float(positive_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("positive_tolerance must be finite and non-negative")
    raw_log_mass = torch.logsumexp(scores, dim=1)
    if bool((raw_log_mass > tolerance).any()):
        maximum = float(raw_log_mass.detach().max().item())
        raise ValueError(
            "Exact slate log-mass exceeded zero beyond numerical tolerance: "
            f"max={maximum:.8g}. Check duplicate/truncated candidates, EOS, and dropout."
        )
    # Clamp only the *reported value* for tiny floating-point noise while using
    # a straight-through correction.  A plain clamp would silently zero the
    # mass gradient exactly where a near-one slate needs a small correction.
    clamped_value = raw_log_mass.clamp(max=0.0)
    log_mass = raw_log_mass + (clamped_value - raw_log_mass).detach()
    return -log_mass, log_mass


def pessimistic_positive_rank(
    scores: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rank of column zero, counting exact negative ties ahead of the positive."""

    scores, mask = _validate_scores(scores, mask)
    return 1 + (
        (scores[:, 1:] >= scores[:, :1]) & mask[:, 1:]
    ).sum(dim=1)


def projected_dual_update(
    current: float,
    observed_mass_loss: float,
    budget: float,
    learning_rate: float,
    maximum: float,
) -> float:
    """One projected-gradient-ascent update for ``E[L_mass] <= budget``."""

    values = [current, observed_mass_loss, budget, learning_rate, maximum]
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("dual update inputs must be finite")
    if current < 0 or budget < 0 or learning_rate <= 0 or maximum <= 0:
        raise ValueError("invalid projected dual hyperparameters")
    if current > maximum:
        raise ValueError("current dual value exceeds its projection maximum")
    updated = current + learning_rate * (observed_mass_loss - budget)
    return min(maximum, max(0.0, updated))


__all__ = [
    "MASS_LOG_TOLERANCE",
    "exact_slate_mass_loss",
    "pessimistic_positive_rank",
    "policy_listwise_loss",
    "projected_dual_update",
]
