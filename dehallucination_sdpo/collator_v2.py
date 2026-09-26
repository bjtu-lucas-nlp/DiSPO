"""Masked full-slate collator for the independent v2 training path.

V1 keeps using :class:`PreferenceCollator`.  V2 always exposes one chosen
branch plus ``max_slate_size - 1`` rejected branches.  A shorter real slate is
represented by deterministic chosen-copy padding and a boolean mask; padded
branches are never response events and must be excluded from every objective
and diagnostic by the v2 trainer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch

from .collator import PreferenceCollator, response_sort_key


@dataclass
class V2PreferenceCollator(PreferenceCollator):
    max_slate_size: int = 20
    preference_neg_num: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_slate_size < 2:
            raise ValueError("max_slate_size must be at least two")
        if not 0 < self.preference_neg_num < self.max_slate_size:
            raise ValueError("preference_neg_num must fit inside max_slate_size")

    def _expected_response_keys(self) -> List[str]:
        return ["chosen"] + [
            f"rejected{index}" for index in range(1, self.max_slate_size)
        ]

    def _response_keys(self, features: Sequence[Dict[str, Any]]) -> List[str]:
        expected = self._expected_response_keys()
        expected_set = set(expected)
        for feature in features:
            present = {
                key
                for key in feature
                if key == "chosen" or key.startswith("rejected")
            }
            if present != expected_set:
                missing = sorted(expected_set - present, key=response_sort_key)
                extra = sorted(present - expected_set, key=response_sort_key)
                raise ValueError(
                    f"{feature.get('id')}: v2 response schema mismatch; "
                    f"missing={missing}, extra={extra}"
                )
        return expected

    def _validated_mask(self, feature: Dict[str, Any]) -> List[bool]:
        raw = feature.get("response_mask")
        if not isinstance(raw, (list, tuple)) or len(raw) != self.max_slate_size:
            raise ValueError(
                f"{feature.get('id')}: response_mask must have "
                f"{self.max_slate_size} entries"
            )
        if any(not isinstance(value, bool) for value in raw):
            raise ValueError(f"{feature.get('id')}: response_mask must be boolean")
        mask = list(raw)
        actual_size = int(feature.get("actual_slate_size", -1))
        if actual_size != sum(mask) or not 2 <= actual_size <= self.max_slate_size:
            raise ValueError(
                f"{feature.get('id')}: actual_slate_size and response_mask disagree"
            )
        if mask != [True] * actual_size + [False] * (
            self.max_slate_size - actual_size
        ):
            raise ValueError(
                f"{feature.get('id')}: valid response slots must form one prefix"
            )
        if not all(mask[: self.preference_neg_num + 1]):
            raise ValueError(
                f"{feature.get('id')}: frozen preference branches are masked"
            )

        chosen = str(feature["chosen"])
        valid_rejected = [
            str(feature[f"rejected{index}"])
            for index in range(1, actual_size)
        ]
        if (
            any(not value for value in valid_rejected)
            or chosen in valid_rejected
            or len(set(valid_rejected)) != len(valid_rejected)
        ):
            raise ValueError(
                f"{feature.get('id')}: valid v2 rejected responses are invalid"
            )
        for index in range(actual_size, self.max_slate_size):
            key = f"rejected{index}"
            if str(feature[key]) != chosen:
                raise ValueError(
                    f"{feature.get('id')}: masked slot {key} must be a chosen copy"
                )
        return mask

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Empty batch")
        masks = [self._validated_mask(feature) for feature in features]
        output = super().__call__(features)
        output["response_mask"] = torch.tensor(masks, dtype=torch.bool)
        output["actual_slate_size"] = torch.tensor(
            [int(feature["actual_slate_size"]) for feature in features],
            dtype=torch.long,
        )
        return output


__all__ = ["V2PreferenceCollator"]
