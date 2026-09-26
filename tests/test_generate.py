import json
import shutil
from pathlib import Path

from dehallucination_sdpo.evaluation import infer_generation_protocol, trim_with_eos


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 9


class SharedPadEosTokenizer:
    pad_token_id = 9
    eos_token_id = 9


def test_trim_uses_eos_boundary_and_preserves_no_eos_pad_tokens():
    # Without EOS, PAD may be a token sampled at max_new_tokens and must remain
    # visible to trie-exit diagnostics.
    assert trim_with_eos([1, 0, 2, 0, 0], Tokenizer()) == [1, 0, 2, 0, 0]
    assert trim_with_eos([1, 0, 2, 9, 0], Tokenizer()) == [1, 0, 2, 9]
    assert trim_with_eos([1, 2, 9, 9], SharedPadEosTokenizer()) == [1, 2, 9]


def test_generation_protocol_uses_actual_beam_width_and_validates_sampling():
    assert infer_generation_protocol({
        "decode_mode": "free", "num_beams": 1, "num_return_sequences": 1,
    }) == "free_greedy"
    assert infer_generation_protocol({
        "decode_mode": "free", "num_beams": 10, "num_return_sequences": 5,
    }) == "free_beam10_return5"
    assert infer_generation_protocol({
        "decode_mode": "sample", "num_beams": 1, "num_return_sequences": 10,
    }) == "nucleus_sample10"
    assert infer_generation_protocol({
        "decode_mode": "sample", "num_beams": 1, "num_return_sequences": 100,
        "top_p": 1.0, "top_k": 0, "ancestral_sampling": True,
    }) == "ancestral_sample100"
    assert infer_generation_protocol({
        "decode_mode": "sample", "num_beams": 1, "num_return_sequences": 100,
        "top_p": 1.0, "top_k": 0,
    }) == "nucleus_sample100"
    try:
        infer_generation_protocol({
            "decode_mode": "sample", "num_beams": 10, "num_return_sequences": 10,
        })
    except ValueError as error:
        assert "num_beams=1" in str(error)
    else:
        raise AssertionError("Beam sampling was mislabeled as nucleus sampling")


def test_generation_binding_rejects_wrong_model_or_artifact(tmp_path: Path):
    import importlib.util
    import sys
    import types

    if "peft" not in sys.modules and importlib.util.find_spec("peft") is None:
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *args, **kwargs: None
        peft_stub.prepare_model_for_kbit_training = lambda model, **kwargs: model
        sys.modules["peft"] = peft_stub

    from dehallucination_sdpo.data import (
        base_model_provenance,
        sha256_file,
        validate_artifact_manifest,
        validate_training_artifact_manifest,
    )
    from scripts.generate import validate_policy_training_binding

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"toy"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"model-weights")
    other_model = tmp_path / "other_model"
    other_model.mkdir()
    (other_model / "config.json").write_text(
        '{"model_type":"other"}', encoding="utf-8"
    )
    (other_model / "model.safetensors").write_bytes(b"other-weights")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    train = artifact / "train.jsonl"
    validation = artifact / "validation.jsonl"
    catalog = artifact / "catalog.json"
    train.write_text('{"id":"train-0"}\n', encoding="utf-8")
    validation.write_text('{"id":"validation-0"}\n', encoding="utf-8")
    catalog.write_text('{"titles":["A"]}\n', encoding="utf-8")
    artifact_manifest = artifact / "manifest.json"
    artifact_manifest.write_text(
        json.dumps({
            "split_counts": {"train": 1, "validation": 1},
            "artifact_sha256": {
                "train": sha256_file(train),
                "validation": sha256_file(validation),
                "catalog": sha256_file(catalog),
            },
        }),
        encoding="utf-8",
    )
    _, evaluated_hashes = validate_artifact_manifest(
        artifact, "validation", full_split_count=1
    )
    _, training_artifact_hashes = validate_training_artifact_manifest(artifact)
    training = {
        "artifact_dir": str(artifact),
        "artifact_manifest_sha256": evaluated_hashes["manifest"],
        "artifact_content_sha256": training_artifact_hashes,
        "base_model_provenance": base_model_provenance(str(model)),
        "training_config": {"max_prompt_length": 1536},
    }
    artifact_hashes = evaluated_hashes
    adapter = {"base_model_name_or_path": str(model)}
    compatibility, _ = validate_policy_training_binding(
        str(model), artifact.resolve(), artifact_hashes, "validation", 1536, adapter, training
    )
    assert compatibility["adapter_declared_base_model_verified"] is True
    legacy_relative = {"base_model_name_or_path": "../../lost-training-cwd/model"}
    legacy_compatibility, _ = validate_policy_training_binding(
        str(model),
        artifact.resolve(),
        artifact_hashes,
        "validation",
        1536,
        legacy_relative,
        training,
    )
    assert legacy_compatibility["adapter_base_model_binding_verified"] is True
    assert legacy_compatibility["adapter_declared_base_model_verified"] is False
    relocated_artifact = tmp_path / "relocated_artifact"
    shutil.copytree(artifact, relocated_artifact)
    _, relocated_hashes = validate_artifact_manifest(
        relocated_artifact, "validation", full_split_count=1
    )
    relocated_compatibility, _ = validate_policy_training_binding(
        str(model),
        relocated_artifact.resolve(),
        relocated_hashes,
        "validation",
        1536,
        adapter,
        training,
    )
    assert relocated_compatibility["artifact_path_verified"] is False
    assert relocated_compatibility["artifact_content_identity_verified"] is True
    relocated_model = tmp_path / "relocated_model"
    shutil.copytree(model, relocated_model)
    relocated_model_compatibility, _ = validate_policy_training_binding(
        str(relocated_model),
        artifact.resolve(),
        artifact_hashes,
        "validation",
        1536,
        adapter,
        training,
    )
    assert relocated_model_compatibility[
        "adapter_declared_base_model_verified"
    ] is True
    try:
        validate_policy_training_binding(
            str(model),
            artifact.resolve(),
            artifact_hashes,
            "validation",
            999,
            adapter,
            training,
        )
    except ValueError as error:
        assert "max_prompt_length" in str(error)
    else:
        raise AssertionError("Generation accepted a prompt budget unlike training")
    for wrong_model, wrong_artifact, expected in (
        (str(other_model), artifact.resolve(), "base model differs"),
        (str(model), (tmp_path / "wrong_artifact").resolve(), ""),
    ):
        try:
            validate_policy_training_binding(
                wrong_model,
                wrong_artifact,
                artifact_hashes,
                "validation",
                1536,
                adapter,
                training,
            )
        except (ValueError, FileNotFoundError) as error:
            if expected:
                assert expected in str(error)
        else:
            raise AssertionError("A wrong model/artifact binding was accepted")
