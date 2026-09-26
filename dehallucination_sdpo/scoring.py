"""Lightweight candidate sequence-scoring primitives."""
from __future__ import annotations

import math
from typing import Mapping, Sequence, Tuple

import torch


@torch.inference_mode()
def sequence_logps_from_batch(
    model,
    batch: Mapping[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mirror trainer response-only sum-log-prob computation exactly."""

    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    attention = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    shifted_labels = labels[:, 1:]
    mask = shifted_labels != -100
    counts = mask.sum(-1)
    if torch.any(counts <= 0):
        raise ValueError("A candidate has no scored response tokens")
    raw_logits = model(
        input_ids=input_ids,
        attention_mask=attention,
        use_cache=False,
    ).logits[:, :-1]
    selected_logits = raw_logits[mask].float()
    targets = shifted_labels[mask]
    token_logps = selected_logits.gather(1, targets[:, None]).squeeze(1)
    token_logps = token_logps - torch.logsumexp(selected_logits, dim=1)
    sequence_index = torch.arange(
        shifted_labels.shape[0], device=device
    )[:, None].expand_as(mask)[mask]
    sums = torch.zeros(
        shifted_labels.shape[0], dtype=token_logps.dtype, device=device
    ).scatter_add(0, sequence_index, token_logps)
    if not torch.isfinite(sums).all():
        raise FloatingPointError("Candidate sequence scores contain NaN or infinity")
    return sums.detach().cpu(), counts.detach().cpu()


def stable_rank(scores: Sequence[float], chosen_index: int) -> Tuple[int, list[int], int]:
    """Rank descending and break exact ties by frozen slate index."""

    if chosen_index < 0 or chosen_index >= len(scores):
        raise ValueError("chosen_index is outside the score list")
    if not all(math.isfinite(float(value)) for value in scores):
        raise FloatingPointError("Candidate scores contain NaN or infinity")
    order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
    rank = order.index(chosen_index) + 1
    chosen_score = float(scores[chosen_index])
    tie_size = sum(float(value) == chosen_score for value in scores)
    return rank, order, tie_size


__all__ = ["sequence_logps_from_batch", "stable_rank"]
