"""Shared S-DPO collator for every training arm."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence


def response_sort_key(key: str) -> Tuple[int, int]:
    if key == "chosen":
        return (0, 0)
    if key == "rejected":
        return (1, 0)
    if key.startswith("rejected"):
        return (1, int(key[len("rejected"):] or 0))
    return (9, 0)


@dataclass
class PreferenceCollator:
    """Tokenize prompt and item separately, append EOS, and mask the prompt.

    This follows the supplied ``utils_compat.py`` response convention while
    fixing two reproducibility issues: response budget is explicit and prompts
    retain the materialized trailing whitespace used by SFT and generation.
    """

    tokenizer: Any
    max_length: int = 2048
    max_prompt_length: int = 1536
    max_response_length: int = 256
    label_pad_token_id: int = -100

    def __post_init__(self) -> None:
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer needs pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.max_prompt_length + self.max_response_length > self.max_length:
            raise ValueError("Prompt and response budgets exceed max_length")

    def _encode(self, text: str) -> List[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _response_keys(self, features: Sequence[Dict[str, Any]]) -> List[str]:
        common = set(features[0])
        for feature in features[1:]:
            common.intersection_update(feature)
        keys = [
            key for key in common
            if key == "chosen" or key == "rejected" or key.startswith("rejected")
        ]
        keys = sorted(keys, key=response_sort_key)
        if "chosen" not in keys or not any(key.startswith("rejected") for key in keys):
            raise ValueError("Batch needs chosen and at least one rejected field")
        return keys

    def _row(self, feature: Dict[str, Any], response_keys: Sequence[str]) -> Dict[str, Any]:
        prompt_ids = self._encode(str(feature["prompt"]))[-self.max_prompt_length:]
        if not prompt_ids:
            raise ValueError(f"Empty prompt for {feature.get('id')}")
        row: Dict[str, Any] = {
            "id": str(feature.get("id", "")),
            "prompt_text": str(feature["prompt"]),
            "prompt_input_ids": prompt_ids,
            "prompt_attention_mask": [1] * len(prompt_ids),
        }
        eos = self.tokenizer.eos_token_id
        for key in response_keys:
            response_ids = self._encode(str(feature[key]))
            if eos is not None and (not response_ids or response_ids[-1] != eos):
                response_ids.append(int(eos))
            response_ids = response_ids[:self.max_response_length]
            if eos is not None and response_ids:
                response_ids[-1] = int(eos)
            full_ids = prompt_ids + response_ids
            row[f"{key}_input_ids"] = full_ids
            row[f"{key}_attention_mask"] = [1] * len(full_ids)
            row[f"{key}_labels"] = [self.label_pad_token_id] * len(prompt_ids) + response_ids
        return row

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Empty batch")
        response_keys = self._response_keys(features)
        rows = [self._row(feature, response_keys) for feature in features]
        output: Dict[str, Any] = {
            "id": [row["id"] for row in rows],
            "prompt_text": [row["prompt_text"] for row in rows],
        }
        for key in [k for k in rows[0] if k not in {"id", "prompt_text"}]:
            tensors = [torch.tensor(row[key], dtype=torch.long) for row in rows]
            if key.endswith("_input_ids"):
                pad_value = int(self.tokenizer.pad_token_id)
            elif key.endswith("_labels"):
                pad_value = self.label_pad_token_id
            elif key.endswith("_attention_mask"):
                pad_value = 0
            else:
                raise ValueError(f"Unexpected collator key: {key}")
            if key.startswith("prompt_"):
                tensors = [tensor.flip(0) for tensor in tensors]
                output[key] = pad_sequence(
                    tensors, batch_first=True, padding_value=pad_value
                ).flip(1)
            else:
                output[key] = pad_sequence(tensors, batch_first=True, padding_value=pad_value)
        return output


@dataclass
class CompletionOnlyCollator:
    """SFT collator sharing exactly the preference prompt/response convention."""

    tokenizer: Any
    max_length: int = 2048
    max_prompt_length: int = 1536
    max_response_length: int = 256
    label_pad_token_id: int = -100

    def __post_init__(self) -> None:
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer needs pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.max_prompt_length + self.max_response_length > self.max_length:
            raise ValueError("Prompt and response budgets exceed max_length")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        rows = []
        eos = self.tokenizer.eos_token_id
        for feature in features:
            prompt = list(self.tokenizer(
                str(feature["prompt"]), add_special_tokens=False
            )["input_ids"])[-self.max_prompt_length:]
            response = list(self.tokenizer(
                str(feature["chosen"]), add_special_tokens=False
            )["input_ids"])
            if eos is not None and (not response or response[-1] != eos):
                response.append(int(eos))
            response = response[:self.max_response_length]
            if eos is not None and response:
                response[-1] = int(eos)
            ids = prompt + response
            rows.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [self.label_pad_token_id] * len(prompt) + response,
            })
        output: Dict[str, torch.Tensor] = {}
        for key in ["input_ids", "attention_mask", "labels"]:
            pad_value = (
                int(self.tokenizer.pad_token_id) if key == "input_ids"
                else self.label_pad_token_id if key == "labels" else 0
            )
            output[key] = pad_sequence(
                [torch.tensor(row[key], dtype=torch.long) for row in rows],
                batch_first=True,
                padding_value=pad_value,
            )
        return output


__all__ = ["PreferenceCollator", "CompletionOnlyCollator"]
