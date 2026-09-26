"""The optional sampling control must not invalidate archived run metadata."""
from copy import deepcopy

from dehallucination_sdpo.data import (
    experimental_training_config,
    training_control_config,
    validate_training_config_values,
)
from test_v2_provenance import _complete_v2_config


def test_backbone_top_k_missing_and_none_preserve_legacy_signature():
    old = _complete_v2_config()
    validate_training_config_values(old)
    inherited = {**old, "sample_top_k": None}
    validate_training_config_values(inherited)
    assert experimental_training_config(old) == experimental_training_config(inherited)


def test_backbone_explicit_top_k_is_bound_to_experiment_signature():
    base = _complete_v2_config()
    full = {**base, "sample_top_k": 0}
    restricted = {**base, "sample_top_k": 20}
    validate_training_config_values(full)
    validate_training_config_values(restricted)
    full_signature = experimental_training_config(full)
    restricted_signature = experimental_training_config(restricted)
    assert full_signature["sample_top_k"] == 0
    assert full_signature != restricted_signature
    # It is a support-objective control, not a change in data/optimizer controls.
    identity = dict(base_model_identity_sha256="model", artifact_content_sha256="data")
    assert training_control_config(full_signature, **identity) == training_control_config(
        restricted_signature, **identity
    )


def test_backbone_top_k_rejects_invalid_metadata():
    for value in (-1, True, 1.5, "0"):
        config = deepcopy(_complete_v2_config())
        config["sample_top_k"] = value
        try:
            validate_training_config_values(config)
        except ValueError as error:
            assert "sample_top_k" in str(error)
        else:
            raise AssertionError(f"Invalid top_k accepted: {value!r}")
