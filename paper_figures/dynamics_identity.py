"""Read-only identity checks, including explicit offline/server-archive handling.

Saved evaluation provenance can be audited without downloading model weights.
That is not equivalent to rehashing the original training files; callers receive
an explicit warning whenever that stronger live-file check is unavailable.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re

from .evidence import EvidenceError
from scripts.evaluate_drift_checkpoints import adapter_hash, file_hash, validate_plan_inputs


def _object(value, label):
    if not isinstance(value, dict):
        raise EvidenceError(f"Missing {label} object")
    return value


def _json(path):
    try:
        return _object(json.loads(path.read_text(encoding="utf-8")), str(path))
    except (OSError, ValueError) as error:
        raise EvidenceError(f"Cannot read identity evidence {path}: {error}") from error


def _path(value, label):
    if not isinstance(value, str) or not value.strip():
        raise EvidenceError(f"Missing {label} path")
    # Lexical normalization preserves inaccessible server identities. Resolving
    # against this machine's cwd would invent a location for server-relative paths.
    return Path(os.path.normpath(os.path.expanduser(value.strip())))


def _sha(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise EvidenceError(f"Missing/invalid {label} SHA-256")
    return value


def _number(value, label, *, integer=False, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (integer and int(value) != value)
            or (positive and value <= 0)):
        raise EvidenceError(f"Invalid {label}")
    return value


def _legacy(config, args, expected_k=None):
    _object(config, "archived training_config")
    if _number(config.get("objective_schema_version", 1), "objective schema", integer=True) != 1:
        raise EvidenceError("Training curves require legacy objective schema 1, never v2 endpoints")
    k = _number(config.get("neg_num"), "legacy K", integer=True)
    if k not in (1, 3) or (expected_k is not None and k != expected_k):
        raise EvidenceError("Legacy training K differs from its curve label/manifest")
    if config.get("seed") != args.seed:
        raise EvidenceError("Archived training seed differs from requested seed")
    if config.get("support_source", "none") != "none":
        raise EvidenceError("Legacy DPO/S-DPO curves cannot contain a support-loss arm")
    for key in ("lambda_nll", "lambda_floor", "lambda_support", "lambda_sequence_nll"):
        if _number(config.get(key, 0), key) != 0:
            raise EvidenceError(f"Legacy DPO/S-DPO curve contains extra objective {key}")
    _number(config.get("beta"), "reward beta", positive=True)
    return int(k)


def _has_weights(path):
    return (path / "adapter_config.json").is_file() and any(
        p.is_file() and p.stat().st_size > 0 and p.suffix in (".bin", ".safetensors")
        for p in path.glob("adapter_model*"))


def _verify_readable_files(plan, warnings):
    """Never turn a readable mismatch into an offline warning."""
    run = _path(plan.get("run_dir"), "training run")
    config_path = run / "run_config.json"
    if config_path.is_file() and file_hash(config_path) != plan["run_config_sha256"]:
        raise EvidenceError("Archived training run_config hash mismatch")
    settings = plan["settings"]
    artifact = _path(settings.get("artifact_dir"), "artifact")
    complete = config_path.is_file()
    for name, expected in settings["artifact_file_sha256"].items():
        path = artifact / name
        if path.is_file():
            if file_hash(path) != expected:
                raise EvidenceError(f"Archived artifact hash mismatch: {name}")
        else:
            complete = False
    for point in plan["points"]:
        adapter = _path(point.get("adapter_path"), "checkpoint adapter")
        has_weights = _has_weights(adapter)
        complete = complete and has_weights
        if has_weights and adapter_hash(adapter) != point["adapter_sha256"]:
            raise EvidenceError("Archived checkpoint adapter hash mismatch")
        if point["step"] > 0:
            if adapter.is_symlink():
                raise EvidenceError("A checkpoint alias is not a saved optimizer-step identity")
            state_path = adapter / "trainer_state.json"
            if state_path.is_file():
                if file_hash(state_path) != point["trainer_state_sha256"]:
                    raise EvidenceError("Archived trainer_state hash mismatch")
                if _json(state_path).get("global_step") != point["step"]:
                    raise EvidenceError("Archived trainer_state global_step differs from plotted step")
            else:
                complete = False
        if point.get("external_reuse") and not (Path(point["eval_dir"]) / "inference_status.json").is_file():
            complete = False
    if complete:
        try:
            validate_plan_inputs(plan)
        except (OSError, ValueError, KeyError) as error:
            raise EvidenceError(f"Live training-input identity verification failed: {error}") from error
    else:
        warnings.append(f"{run}: offline archive audit used saved evaluation provenance; original "
                        "weights/config/state/artifacts were not all accessible and could not all be re-read. "
                        "Any accessible original files were still hash-checked.")


def validate_trajectory_identity(data, args):
    """Validate assembled measured curves without requiring server paths locally."""
    warnings = []
    for curve in data.get("curves", []):
        plan = _object(curve.get("manifest"), "trajectory manifest")
        run = _path(plan.get("run_dir"), "training run")
        if not run.is_absolute():
            raise EvidenceError("Trajectory run_dir must retain its absolute archived server identity")
        run_sha = _sha(plan.get("run_config_sha256"), "training run_config")
        settings = _object(plan.get("settings"), "trajectory settings")
        sft = _path(plan.get("sft_adapter"), "SFT initialization")
        if _path(settings.get("sft_adapter"), "settings SFT") != sft:
            raise EvidenceError("Trajectory SFT paths disagree")
        hashes = _object(settings.get("artifact_file_sha256"), "artifact hashes")
        for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json"):
            _sha(hashes.get(name), name)
        indexed = {}
        for point in plan.get("points", []):
            step = _number(point.get("step"), "checkpoint step", integer=True)
            if step < 0 or step in indexed:
                raise EvidenceError("Trajectory steps must be unique and nonnegative")
            adapter = _path(point.get("adapter_path"), "checkpoint adapter")
            _sha(point.get("adapter_sha256"), "checkpoint adapter")
            if step == 0:
                if adapter != sft:
                    raise EvidenceError("Step zero adapter is not the archived SFT initialization")
            else:
                if adapter != run / f"checkpoint-{int(step)}":
                    raise EvidenceError("Every plotted step must name its own checkpoint-N in the same run; final_adapter is excluded")
                _sha(point.get("trainer_state_sha256"), "checkpoint trainer_state")
            indexed[int(step)] = point
        if 0 not in indexed:
            raise EvidenceError("Trajectory manifest lacks SFT step zero")
        measured = curve.get("points", [])
        groups = curve.get("metadata", [])
        if len(measured) != len(groups) or len(measured) < 3:
            raise EvidenceError("Each measured trajectory point needs ranking/generation provenance")
        measured_steps = [p.get("step") for p in measured]
        if (len(set(measured_steps)) != len(measured_steps) or measured_steps[0] != 0
                or sum(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in measured_steps) < 2):
            raise EvidenceError("A measured curve needs unique SFT step zero and at least two saved training steps")
        expected_config = None
        for point, group in zip(measured, groups):
            step = point.get("step")
            archived = indexed.get(step)
            if archived is None or archived.get("status") != "completed":
                raise EvidenceError("Measured point does not correspond to a completed manifest point")
            manifest_ids = set()
            for mode in ("ranking", "greedy"):
                metrics = _object(group.get(mode), f"{mode} metrics")
                provenance = _object(metrics.get("policy_training_run_provenance"), "training provenance")
                if provenance.get("checkpoint_binding_verified") is not True:
                    raise EvidenceError("Checkpoint metrics lack verified training provenance")
                manifest_ids.add(_sha(provenance.get("policy_manifest_sha256"), "policy manifest"))
                if metrics.get("policy_adapter_sha256") != archived["adapter_sha256"]:
                    raise EvidenceError("Metric policy hash differs from plotted checkpoint")
                if _path(metrics.get("adapter_path"), "metric adapter") != _path(archived["adapter_path"], "planned adapter"):
                    raise EvidenceError("Metric adapter path differs from plotted checkpoint")
                for key, name in (("split_sha256", "validation.jsonl"), ("catalog_sha256", "catalog.json"),
                                  ("manifest_sha256", "manifest.json")):
                    if metrics.get(key) != hashes[name]:
                        raise EvidenceError(f"Checkpoint metric {key} differs from trajectory inputs")
                if not step:
                    if metrics.get("training_family") != "sft":
                        raise EvidenceError("Step zero must be an SFT policy")
                    _sha(provenance.get("sha256"), "SFT run_config")
                    continue
                if provenance.get("sha256") != run_sha:
                    raise EvidenceError("Checkpoint provenance run_config hash differs from trajectory")
                if _path(provenance.get("path"), "provenance run_config") != run / "run_config.json":
                    raise EvidenceError("Checkpoint provenance belongs to another training run")
                config = _object(provenance.get("training_config"), "training_config")
                k = _legacy(config, args, curve.get("training_k"))
                if plan.get("training_neg_num") != k or metrics.get("training_neg_num") != k:
                    raise EvidenceError("Checkpoint K differs from its manifest/metrics")
                if metrics.get("training_family") != "preference":
                    raise EvidenceError("Training points must be legacy preference checkpoints")
                if config.get("beta") != settings.get("beta"):
                    raise EvidenceError("Archived reward beta differs from trajectory settings")
                if metrics.get("sft_initialization_adapter_sha256") != indexed[0]["adapter_sha256"]:
                    raise EvidenceError("Checkpoint initialization differs from measured SFT")
                if expected_config is None:
                    expected_config = config
                elif expected_config != config:
                    raise EvidenceError("Training configuration changes within one checkpoint trajectory")
                for key in ("batch_size", "gradient_accumulation_steps", "num_train_epochs"):
                    recorded = plan.get("training_metadata", {}).get(key)
                    if recorded is not None and recorded != config.get(key):
                        raise EvidenceError(f"Trajectory {key} differs from archived metric training_config")
            if len(manifest_ids) != 1:
                raise EvidenceError("Ranking and generation were bound to different policy manifests")
            readable_manifest = _path(archived["adapter_path"], "planned adapter") / "policy_manifest.json"
            if readable_manifest.is_file() and file_hash(readable_manifest) not in manifest_ids:
                raise EvidenceError("Readable policy_manifest hash differs from saved metric provenance")
        try:
            _verify_readable_files(plan, warnings)
        except EvidenceError:
            raise
        except (OSError, ValueError, KeyError) as error:
            raise EvidenceError(f"Original training-input verification failed: {error}") from error
    if not data.get("curves"):
        raise EvidenceError("No checkpoint curves to verify")
    return warnings


def _log_dataset(config, args, warnings):
    artifact = _path(config.get("artifact_dir"), "training artifact")
    manifest_path = artifact / "manifest.json"
    if manifest_path.is_file():
        dataset = _json(manifest_path).get("dataset")
        expected_hash = config.get("training_input_snapshot", {}).get("artifact_content_sha256", {}).get("manifest")
        if expected_hash and file_hash(manifest_path) != expected_hash:
            raise EvidenceError("Log artifact manifest differs from process-start snapshot")
        if dataset != args.dataset:
            raise EvidenceError("Log artifact dataset differs from requested dataset")
        if config.get("dataset", dataset) != dataset:
            raise EvidenceError("Log config and artifact manifest disagree on dataset")
        return
    match = re.fullmatch(r"legacy_noise1_(.+)_prompt\d+_neg\d+", artifact.name)
    path_dataset = match.group(1) if match else None
    dataset = config.get("dataset", path_dataset)
    if dataset != args.dataset or (path_dataset is not None and path_dataset != dataset):
        raise EvidenceError("Cannot verify log dataset from an accessible manifest, explicit config, or exact legacy artifact name")
    warnings.append(f"{artifact}: artifact manifest unavailable; dataset checked using "
                    "archived config/exact legacy artifact directory name, not re-read artifact contents.")


def validate_log_identity(curves, args):
    """Prevent different datasets, initializations or reward scales sharing labels."""
    if not curves:
        raise EvidenceError("No training log curves to verify")
    warnings, configs = [], []
    for curve in curves:
        config = _object(curve.get("run_config"), "log run_config")
        _legacy(config, args, curve.get("training_k"))
        _log_dataset(config, args, warnings)
        for key in ("batch_size", "gradient_accumulation_steps"):
            _number(config.get(key), key, integer=True, positive=True)
        configs.append(config)
    for key in ("model_name", "sft_adapter", "artifact_dir"):
        values = {_path(c.get(key), key) for c in configs}
        if len(values) != 1:
            raise EvidenceError(f"Compared log curves have different {key} identities")
    for key in ("beta", "batch_size", "gradient_accumulation_steps"):
        if len({c.get(key) for c in configs}) != 1:
            raise EvidenceError(f"Compared log curves have different {key}")
    snapshots = [c.get("training_input_snapshot") for c in configs]
    if all(isinstance(s, dict) for s in snapshots):
        for label, get in (
            ("base model", lambda s: s.get("base_model_provenance", {}).get("identity_sha256")),
            ("artifact", lambda s: s.get("artifact_content_sha256")),
            ("SFT initialization", lambda s: s.get("input_adapters", {}).get("sft_adapter", {}).get("adapter_content_sha256")),
        ):
            values = [get(s) for s in snapshots]
            if any(v is None for v in values):
                warnings.append(f"Log {label} process-start content identity is missing; archived paths agree only.")
            elif len({json.dumps(v, sort_keys=True) for v in values}) != 1:
                raise EvidenceError(f"Compared log curves have different process-start {label} content")
    else:
        warnings.append("Training input snapshots unavailable for some logs; matching archived base/SFT/artifact "
                        "paths do not prove historical weight/content identity.")
    return sorted(set(warnings))
