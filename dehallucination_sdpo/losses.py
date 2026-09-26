"""Losses used by every experimental arm."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def sdpo_loss(
    chosen_log_ratio: torch.Tensor,
    rejected_log_ratios: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Stable multi-negative S-DPO loss, returning one value per example."""
    if chosen_log_ratio.ndim != 1 or rejected_log_ratios.ndim != 2:
        raise ValueError("Expected chosen [B] and rejected [B,K]")
    if chosen_log_ratio.shape[0] != rejected_log_ratios.shape[0]:
        raise ValueError("Batch sizes differ")
    log_sum = torch.logsumexp(
        float(beta) * (rejected_log_ratios - chosen_log_ratio.unsqueeze(1)), dim=1
    )
    return F.softplus(log_sum)


def log_allowed_mass(
    logits: torch.Tensor,
    allowed_token_ids: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Log probability mass of each row's allowed token set."""
    if logits.ndim != 2 or logits.shape[0] != len(allowed_token_ids):
        raise ValueError("Need logits [N,V] and N allowed-token sets")
    denominator = torch.logsumexp(logits, dim=-1)
    numerator = []
    for row, raw_ids in enumerate(allowed_token_ids):
        ids = sorted({int(token_id) for token_id in raw_ids})
        if not ids:
            raise ValueError(f"Empty allowed-token set at row {row}")
        if ids[0] < 0 or ids[-1] >= logits.shape[1]:
            raise ValueError(f"Allowed token outside vocabulary at row {row}")
        index = torch.tensor(ids, dtype=torch.long, device=logits.device)
        numerator.append(torch.logsumexp(logits[row].index_select(0, index), dim=0))
    return (torch.stack(numerator) - denominator).clamp(max=0.0)


def support_loss(logits: torch.Tensor, allowed_token_ids: Sequence[Sequence[int]]) -> torch.Tensor:
    return -log_allowed_mass(logits, allowed_token_ids)
