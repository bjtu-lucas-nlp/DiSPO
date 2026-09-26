"""Small model-state helpers used only by the DeHall-SDPO v2 entry point."""
from __future__ import annotations

from typing import Any, Dict
from torch.nn.modules.dropout import _DropoutNd


_CONFIG_DROPOUT_FIELDS = (
    "attention_dropout",
    "hidden_dropout",
    "hidden_dropout_prob",
    "activation_dropout",
    "resid_pdrop",
    "embd_pdrop",
    "summary_first_dropout",
)


def _unique_configs(model):
    seen = set()
    for module_name, module in model.named_modules():
        config = getattr(module, "config", None)
        if config is None or id(config) in seen:
            continue
        seen.add(id(config))
        yield module_name or "<root>", config


def zero_training_dropout(model) -> Dict[str, Any]:
    """Make candidate micro-batches evaluations of one deterministic policy.

    Preference training resumes an existing PEFT adapter, so CLI LoRA dropout
    arguments do not override the adapter configuration.  V2 explicitly sets
    every instantiated Dropout probability to zero and records what changed.
    All v2 comparison arms must use the same override.
    """

    changed = []
    already_zero = 0
    for name, module in model.named_modules():
        if not isinstance(module, _DropoutNd):
            continue
        original = float(module.p)
        if original == 0.0:
            already_zero += 1
            continue
        module.p = 0.0
        changed.append({"module": name, "original_p": original})
    changed_config = []
    for owner, config in _unique_configs(model):
        for field in _CONFIG_DROPOUT_FIELDS:
            if not hasattr(config, field):
                continue
            value = getattr(config, field)
            if value is None:
                continue
            try:
                original = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Unsupported functional-dropout config {owner}.{field}={value!r}"
                )
            if original == 0.0:
                continue
            setattr(config, field, 0.0)
            changed_config.append(
                {"config_owner": owner, "field": field, "original_p": original}
            )
    return {
        "mode": "zero_all_torch_dropout",
        "n_modules_changed": len(changed),
        "n_modules_already_zero": already_zero,
        "original_probabilities": sorted({entry["original_p"] for entry in changed}),
        "modules_changed": changed,
        "config_fields_changed": changed_config,
    }


def assert_training_dropout_zero(model) -> None:
    nonzero = [
        (name, float(module.p))
        for name, module in model.named_modules()
        if isinstance(module, _DropoutNd) and float(module.p) != 0.0
    ]
    if nonzero:
        preview = ", ".join(f"{name}={value}" for name, value in nonzero[:5])
        raise ValueError(f"V2 exact scoring requires zero training dropout; found {preview}")
    nonzero_config = []
    for owner, config in _unique_configs(model):
        for field in _CONFIG_DROPOUT_FIELDS:
            if hasattr(config, field) and getattr(config, field) is not None:
                value = float(getattr(config, field))
                if value != 0.0:
                    nonzero_config.append((owner, field, value))
    if nonzero_config:
        preview = ", ".join(
            f"{owner}.{field}={value}"
            for owner, field, value in nonzero_config[:5]
        )
        raise ValueError(
            f"V2 exact scoring requires zero configured dropout; found {preview}"
        )


__all__ = ["assert_training_dropout_zero", "zero_training_dropout"]
