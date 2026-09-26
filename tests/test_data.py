from pathlib import Path

import json
import os

from dehallucination_sdpo.data import (
    PromptRenderer,
    adapter_run_config_provenance,
    base_model_provenance,
    capture_training_input_snapshot,
    catalog_scope_from_manifest,
    experimental_training_config,
    materialize_split,
    peft_adapter_provenance,
    preference_view,
    sha256_file,
    training_implementation_provenance,
    validate_artifact_manifest,
    write_policy_manifest,
)


def test_materialization_matches_sft_prompt_key_and_nests_negatives(tmp_path: Path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(
        "History [HistoryHere]. Choose from the following 10 movie titles: [CansHere]. Answer:\n",
        encoding="utf-8",
    )
    renderer = PromptRenderer(prompt, seed=1958)
    raw = [{
        "userId": 7,
        "historyList": ["Old Movie"],
        "itemList": ["A", "B", "C", "D"],
        "trueSelection": "B",
    }]
    rows1 = materialize_split(raw, "train", renderer, max_negatives=3, seed=1958)
    rows2 = materialize_split(raw, "train", renderer, max_negatives=3, seed=1958)
    assert rows1 == rows2
    assert "following 4 movie titles" in rows1[0]["prompt"]
    assert rows1[0]["prompt"].endswith(" ")
    k1 = preference_view(rows1, 1)[0]
    k3 = preference_view(rows1, 3)[0]
    assert k1["rejected1"] == k3["rejected1"]
    assert set(rows1[0]["negative_pool"]) == {"A", "C", "D"}


def test_manifest_validation_and_catalog_scope_are_fail_fast(tmp_path: Path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    split = artifact / "validation.jsonl"
    catalog = artifact / "catalog.json"
    split.write_text('{"id":"validation-00000000"}\n', encoding="utf-8")
    catalog.write_text('{"titles":["Movie A"]}\n', encoding="utf-8")
    manifest = {
        "catalog_definition": "observed-title union over frozen splits",
        "split_counts": {"validation": 1},
        "artifact_sha256": {
            "validation": sha256_file(split),
            "catalog": sha256_file(catalog),
        },
    }
    (artifact / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    loaded, hashes = validate_artifact_manifest(
        artifact, "validation", full_split_count=1
    )
    assert catalog_scope_from_manifest(loaded) == "observed_union"
    assert hashes["split"] == manifest["artifact_sha256"]["validation"]

    split.write_text('{"id":"changed"}\n', encoding="utf-8")
    try:
        validate_artifact_manifest(artifact, "validation", full_split_count=1)
    except ValueError as error:
        assert "hash mismatch" in str(error)
    else:
        raise AssertionError("Tampered frozen split was accepted")


def test_peft_adapter_provenance_changes_with_weights(tmp_path: Path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r":32}', encoding="utf-8")
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"first")
    first = peft_adapter_provenance(str(adapter), "policy")
    assert first is not None and first["content_sha256"]
    weights.write_bytes(b"second")
    second = peft_adapter_provenance(str(adapter), "policy")
    assert second is not None
    assert first["content_sha256"] != second["content_sha256"]


def test_adapter_run_config_provenance_records_true_training_seed(tmp_path: Path):
    run = tmp_path / "run"
    adapter = run / "final_model"
    adapter.mkdir(parents=True)
    config = run / "run_config.json"
    config.write_text(
        json.dumps({"seed": 2027, "run_name": "toy", "model_name": "base"}),
        encoding="utf-8",
    )
    first = adapter_run_config_provenance(str(adapter), "policy_training")
    assert first["found"] is True
    assert first["training_seed"] == 2027
    assert first["sha256"] == sha256_file(config)
    config.write_text(
        json.dumps({"seed": 2028, "run_name": "toy", "model_name": "base"}),
        encoding="utf-8",
    )
    second = adapter_run_config_provenance(str(adapter), "policy_training")
    assert second["training_seed"] == 2028
    assert second["sha256"] != first["sha256"]


def test_policy_manifest_binds_adapter_run_config_model_and_artifact(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"toy"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"base-weights")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    train_path = artifact / "train.jsonl"
    validation_path = artifact / "validation.jsonl"
    catalog_path = artifact / "catalog.json"
    train_path.write_text('{"id":"train-0"}\n', encoding="utf-8")
    validation_path.write_text('{"id":"validation-0"}\n', encoding="utf-8")
    catalog_path.write_text('{"titles":["A"]}\n', encoding="utf-8")
    artifact_manifest = {
        "dataset": "toy",
        "split_counts": {"train": 1, "validation": 1},
        "artifact_sha256": {
            "train": sha256_file(train_path),
            "validation": sha256_file(validation_path),
            "catalog": sha256_file(catalog_path),
        },
    }
    (artifact / "manifest.json").write_text(
        json.dumps(artifact_manifest), encoding="utf-8"
    )
    run = tmp_path / "run"
    adapter = run / "final_model"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"r": 4, "base_model_name_or_path": str(model)}),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    config = run / "run_config.json"
    training_config = {
                "seed": 1958,
                "run_name": "toy",
                "model_name": str(model),
                "artifact_dir": str(artifact),
                "output_dir": str(run),
                "resume_adapter": "",
                "batch_size": 4,
                "gradient_accumulation_steps": 4,
                "num_train_epochs": 3.0,
                "learning_rate": 1e-5,
                "eval_step": 0.1,
                "logging_steps": 1,
                "logging_nan_inf_filter": False,
                "save_total_limit": 20,
                "max_prompt_length": 32,
                "max_response_length": 8,
                "cutoff_len": 40,
                "max_train_samples": 0,
                "max_validation_samples": 0,
                "load_in_4bit": True,
                "lora_r": 32,
                "lora_alpha": 8,
                "lora_dropout": 0.1,
                "runtime_provenance": {
                    "torch": "test",
                    "transformers": "test",
                    "peft": "test",
                    "datasets": "test",
                    "cuda_available": True,
                    "bf16_supported": True,
                },
            }
    training_config["training_implementation_provenance"] = (
        training_implementation_provenance(training_config)
    )
    training_config["training_input_snapshot"] = capture_training_input_snapshot(
        training_config
    )
    config.write_text(json.dumps(training_config), encoding="utf-8")
    manifest = write_policy_manifest(adapter, config)
    assert manifest["completed"] is True
    assert manifest["base_model_provenance"]["weight_content_hashed"] is True
    assert manifest["artifact_content_sha256"]["train"] == sha256_file(train_path)
    provenance = adapter_run_config_provenance(str(adapter), "policy")
    assert provenance["checkpoint_binding_verified"] is True
    assert provenance["training_seed"] == 1958
    legacy_config = dict(training_config)
    legacy_config.pop("runtime_provenance")
    legacy_config.pop("training_implementation_provenance")
    legacy_config.pop("training_input_snapshot")
    config.write_text(json.dumps(legacy_config), encoding="utf-8")
    legacy_manifest = write_policy_manifest(
        adapter, config, source="posthoc_binding_existing_run_config"
    )
    assert legacy_manifest["policy_manifest_schema_version"] == 3
    assert legacy_manifest["training_implementation_status"] == "unavailable_at_training"
    assert legacy_manifest["training_input_snapshot_capture"] == (
        "posthoc_binding_current_state_not_historical"
    )
    assert adapter_run_config_provenance(str(adapter), "legacy_policy")[
        "checkpoint_binding_verified"
    ] is True
    original_train = train_path.read_text(encoding="utf-8")
    train_path.write_text('{"id":"tampered"}\n', encoding="utf-8")
    try:
        write_policy_manifest(
            adapter, config, source="posthoc_binding_existing_run_config"
        )
    except ValueError as error:
        assert "hash mismatch" in str(error)
    else:
        raise AssertionError("A policy manifest bound tampered training content")
    train_path.write_text(original_train, encoding="utf-8")
    config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    try:
        adapter_run_config_provenance(str(adapter), "policy")
    except ValueError as error:
        assert "run_config hash mismatch" in str(error)
    else:
        raise AssertionError("A stale adapter/run_config binding was accepted")


def test_base_model_identity_changes_with_actual_weight_content(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"toy"}', encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_bytes(b"AAAA-same-length")
    original_stat = weights.stat()
    first = base_model_provenance(str(model))
    assert first["weight_content_hashed"] is True
    weights.write_bytes(b"BBBB-same-length")
    os.utime(
        weights,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    second = base_model_provenance(str(model))
    assert first["identity_sha256"] != second["identity_sha256"]


def test_seed_invariant_training_signature_detects_real_hyperparameter_drift():
    base = {
        "seed": 1958,
        "run_name": "seed1958",
        "output_dir": "/runs/1958",
        "model_name": "/models/Mistral",
        "artifact_dir": "/artifacts/movielens",
        "sft_adapter": "/sft/seed1958",
        "neg_num": 3,
        "beta": 0.1,
        "learning_rate": 1e-5,
        "warmup_ratio": 0.05,
        "num_train_epochs": 3.0,
        "lora_r": 32,
    }
    same_arm_other_seed = {
        **base,
        "seed": 2027,
        "run_name": "seed2027",
        "output_dir": "/runs/2027",
        "sft_adapter": "/sft/seed2027",
    }
    assert experimental_training_config(base) == experimental_training_config(
        same_arm_other_seed
    )
    for field, value in (
        ("beta", 0.2),
        ("learning_rate", 2e-5),
        ("warmup_ratio", 0.1),
        ("num_train_epochs", 2.0),
        ("lora_r", 16),
    ):
        changed = {**same_arm_other_seed, field: value}
        assert experimental_training_config(base) != experimental_training_config(
            changed
        )


def test_legacy_snapshot_relocation_ignores_paths_but_not_content_identity():
    from scripts.bind_policy_manifest import snapshot_content_identity

    archived = {
        "base_model_provenance": {
            "identifier": "/old/model",
            "resolved_path": "/old/model",
            "identity_sha256": "a" * 64,
        },
        "artifact_content_sha256": {
            "train": "b" * 64,
            "validation": "c" * 64,
            "catalog": "d" * 64,
            "manifest": "e" * 64,
        },
        "training_artifact_content_sha256": "f" * 64,
        "input_adapters": {
            "sft_adapter": {
                "adapter_content_sha256": "1" * 64,
                "training_seed": 1958,
                "policy_manifest_sha256": "2" * 64,
            }
        },
    }
    relocated = json.loads(json.dumps(archived))
    relocated["base_model_provenance"]["identifier"] = "/new/model-copy"
    relocated["base_model_provenance"]["resolved_path"] = "/new/model-copy"
    relocated["input_adapters"]["sft_adapter"][
        "policy_manifest_sha256"
    ] = "3" * 64
    assert snapshot_content_identity(archived) == snapshot_content_identity(relocated)
    relocated["base_model_provenance"]["identity_sha256"] = "9" * 64
    assert snapshot_content_identity(archived) != snapshot_content_identity(relocated)


def test_bind_config_lookup_never_silently_falls_back_or_guesses(tmp_path: Path):
    from scripts.bind_policy_manifest import locate_existing_config

    adapter = tmp_path / "run" / "final_model"
    adapter.mkdir(parents=True)
    try:
        locate_existing_config(adapter, str(tmp_path / "missing.json"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("A missing explicit --run_config silently fell back")

    (adapter / "run_config.json").write_text('{"seed":1}', encoding="utf-8")
    (adapter.parent / "run_config.json").write_text('{"seed":2}', encoding="utf-8")
    try:
        locate_existing_config(adapter, "")
    except ValueError as error:
        assert "Conflicting run_config" in str(error)
    else:
        raise AssertionError("Conflicting nearby run configs were guessed")

    moved_adapter = tmp_path / "moved" / "final_model"
    moved_adapter.mkdir(parents=True)
    legacy = moved_adapter / "legacy_relocated_run_config.json"
    legacy.write_text('{"seed":1958}', encoding="utf-8")
    (moved_adapter / "policy_manifest.json").write_text(
        json.dumps(
            {
                "run_config_path": "/obsolete/server/run_config.json",
                "run_config_sha256": sha256_file(legacy),
            }
        ),
        encoding="utf-8",
    )
    assert locate_existing_config(moved_adapter, "") == legacy
