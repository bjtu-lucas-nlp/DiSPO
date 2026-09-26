#!/usr/bin/env python3
"""Bind an existing PEFT adapter to auditable training provenance.

Current training scripts create this manifest automatically.  This migration
entry point exists for already-completed checkpoints and never guesses a seed
from a directory name.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dehallucination_sdpo.data import (
    POLICY_MANIFEST_NAME,
    capture_training_input_snapshot,
    required_training_config_fields,
    sha256_file,
    sha256_json,
    training_implementation_provenance,
    validate_training_config_values,
    write_policy_manifest,
)


RELOCATABLE_PATH_FIELDS = (
    "model_name",
    "artifact_dir",
    "output_dir",
    "resume_adapter",
    "sft_adapter",
    "trainer_resume",
)


def snapshot_content_identity(snapshot: object) -> dict:
    """Drop only deployment paths and rebound-manifest metadata from a snapshot."""

    if not isinstance(snapshot, dict):
        raise ValueError("Archived training_input_snapshot must be a JSON object")
    base = snapshot.get("base_model_provenance")
    artifacts = snapshot.get("artifact_content_sha256")
    inputs = snapshot.get("input_adapters")
    if (
        not isinstance(base, dict)
        or not str(base.get("identity_sha256") or "")
        or not isinstance(artifacts, dict)
        or not artifacts
        or not isinstance(inputs, dict)
    ):
        raise ValueError(
            "Archived training_input_snapshot lacks base/artifact/adapter identities"
        )
    input_identities = {}
    for field, value in sorted(inputs.items()):
        if (
            not isinstance(value, dict)
            or not str(value.get("adapter_content_sha256") or "")
            or value.get("training_seed") is None
        ):
            raise ValueError(
                f"Archived training_input_snapshot has invalid {field} identity"
            )
        input_identities[field] = {
            "adapter_content_sha256": value["adapter_content_sha256"],
            "training_seed": int(value["training_seed"]),
        }
    return {
        "base_model_identity_sha256": base["identity_sha256"],
        "artifact_content_sha256": artifacts,
        "training_artifact_content_sha256": snapshot.get(
            "training_artifact_content_sha256"
        ),
        "input_adapters": input_identities,
    }


def apply_path_relocation(
    config: dict, source_run_config: Path, overrides: dict[str, str]
) -> dict:
    """Copy one config, changing only explicit path fields with audited identity checks."""

    relocated = dict(config)
    changes = {}
    for field, relocated_value in overrides.items():
        if field not in RELOCATABLE_PATH_FIELDS:
            raise ValueError(f"Non-path training field cannot be relocated: {field}")
        if not isinstance(relocated_value, str):
            raise TypeError(f"Relocated {field} must be a string")
        changes[field] = {
            "archived_value": config.get(field),
            "relocated_value": relocated_value,
        }
        relocated[field] = relocated_value
    archived_snapshot = relocated.get("training_input_snapshot")
    if archived_snapshot is not None:
        current_snapshot = capture_training_input_snapshot(relocated)
        if snapshot_content_identity(archived_snapshot) != snapshot_content_identity(
            current_snapshot
        ):
            raise ValueError(
                "Relocated base weights, artifact content, or input adapter identity "
                "differs from the archived training snapshot"
            )
        relocated.pop("training_input_snapshot")
    relocation_provenance = {
        "source_run_config_path_at_binding": str(source_run_config),
        "source_run_config_sha256": sha256_file(source_run_config),
        "only_path_fields_changed": True,
        "relocated_fields": changes,
    }
    if archived_snapshot is not None:
        relocation_provenance["archived_training_input_snapshot_sha256"] = (
            sha256_json(archived_snapshot)
        )
        relocation_provenance["archived_snapshot_content_identity_verified"] = True
    relocated["legacy_relocation_provenance"] = relocation_provenance
    return relocated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument(
        "--run_config",
        default="",
        help=(
            "Existing truthful run_config.json; default searches adapter/parent and "
            "manifest-hash-matched legacy configs."
        ),
    )
    for field in RELOCATABLE_PATH_FIELDS:
        parser.add_argument(
            f"--relocate_{field}",
            default=None,
            help=(
                f"Replace only the archived {field} path after copying the exact "
                "training resource to this machine. Non-path training fields are "
                "copied unchanged and the original config hash is retained."
            ),
        )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--reconstructed_run_config",
        default="",
        help=(
            "Complete JSON reconstructed from the archived command. Use when no "
            "config exists or to fill an archived partial config without changing "
            "any recorded field; formal provenance never guesses defaults."
        ),
    )
    parser.add_argument(
        "--attest_current_checkout_as_training_implementation",
        action="store_true",
        help=(
            "Explicitly attest that the current local training source is the source "
            "used by a legacy checkpoint whose run_config predates code hashing. "
            "The binding remains user-attested posthoc."
        ),
    )
    return parser.parse_args()


def locate_existing_config(adapter: Path, raw: str) -> Path | None:
    if raw:
        explicit = Path(raw).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit
    manifest_path = adapter / POLICY_MANIFEST_NAME
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    if manifest is not None and not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must contain one JSON object")
    possible = [
        adapter / "run_config.json",
        adapter.parent / "run_config.json",
        adapter / "legacy_run_config.json",
        adapter / "legacy_relocated_run_config.json",
    ]
    if isinstance(manifest, dict) and manifest.get("run_config_path"):
        possible.insert(
            0,
            Path(str(manifest["run_config_path"])).expanduser().resolve(),
        )
    candidates = [candidate for candidate in possible if candidate.is_file()]
    if not candidates:
        return None
    recorded_hash = str((manifest or {}).get("run_config_sha256") or "")
    hash_matches = [
        candidate
        for candidate in candidates
        if recorded_hash and sha256_file(candidate) == recorded_hash
    ]
    if hash_matches:
        return hash_matches[0]
    if len({sha256_file(candidate) for candidate in candidates}) > 1:
        raise ValueError(
            "Conflicting run_config.json files were found beside the adapter; pass "
            "--run_config explicitly after checking the archived command"
        )
    return candidates[0]


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter_path).expanduser().resolve()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(adapter / "adapter_config.json")
    manifest = adapter / POLICY_MANIFEST_NAME
    if manifest.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest} already exists; inspect it or pass --overwrite explicitly"
        )
    relocation_overrides = {
        field: getattr(args, f"relocate_{field}")
        for field in RELOCATABLE_PATH_FIELDS
        if getattr(args, f"relocate_{field}") is not None
    }
    run_config = locate_existing_config(adapter, args.run_config)
    recovered_config = None
    reconstructed_path = None
    if args.reconstructed_run_config:
        reconstructed_path = Path(args.reconstructed_run_config).expanduser().resolve()
        if not reconstructed_path.is_file():
            raise FileNotFoundError(reconstructed_path)
        recovered_config = json.loads(reconstructed_path.read_text(encoding="utf-8"))
        if not isinstance(recovered_config, dict):
            raise ValueError(f"{reconstructed_path} must contain one JSON object")
        if run_config is not None:
            archived_partial = json.loads(run_config.read_text(encoding="utf-8"))
            if not isinstance(archived_partial, dict):
                raise ValueError(f"{run_config} must contain one JSON object")
            if not required_training_config_fields(archived_partial):
                raise ValueError(
                    "A complete archived run_config already exists; reconstructed "
                    "metadata cannot override it"
                )
            conflicts = sorted(
                key
                for key, value in archived_partial.items()
                if key not in recovered_config or recovered_config[key] != value
            )
            if conflicts:
                raise ValueError(
                    "Recovered config conflicts with fields already recorded in the "
                    f"archived partial config: {conflicts}"
                )
            recovered_config["legacy_reconstruction_provenance"] = {
                "partial_run_config_path_at_binding": str(run_config),
                "partial_run_config_sha256": sha256_file(run_config),
                "reconstructed_source_path_at_binding": str(reconstructed_path),
                "reconstructed_source_sha256": sha256_file(reconstructed_path),
                "all_recorded_partial_fields_preserved": True,
            }
            run_config = None
    source = "posthoc_binding_existing_run_config"
    if run_config is None:
        if not args.reconstructed_run_config:
            raise ValueError(
                "No run_config.json was found. Supply --reconstructed_run_config with "
                "a complete JSON copied/reconstructed from the archived command. "
                "Individual legacy flags and defaults are not formal provenance."
            )
        reconstructed = recovered_config
        if not isinstance(reconstructed, dict):
            raise AssertionError("Recovered run config was not loaded")
        if relocation_overrides:
            if reconstructed_path is None:
                raise AssertionError("Reconstructed config path was not recorded")
            reconstructed = apply_path_relocation(
                reconstructed, reconstructed_path, relocation_overrides
            )
        if (
            "training_implementation_provenance" not in reconstructed
            and args.attest_current_checkout_as_training_implementation
        ):
            reconstructed["training_implementation_provenance"] = (
                training_implementation_provenance(reconstructed)
            )
        missing = required_training_config_fields(reconstructed)
        if missing:
            raise ValueError(
                "Reconstructed run_config is incomplete; recover these exact fields "
                f"from the archived command/config: {missing}"
            )
        validate_training_config_values(reconstructed)
        filename = (
            "legacy_relocated_run_config.json"
            if relocation_overrides
            else "legacy_run_config.json"
        )
        run_config = adapter / filename
        if run_config.exists() and not args.overwrite:
            raise FileExistsError(
                f"{run_config} exists; inspect it or pass --overwrite explicitly"
            )
        temporary_run_config = adapter / f"{filename}.in_progress"
        temporary_run_config.write_text(
            json.dumps(reconstructed, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_run_config.replace(run_config)
        source = (
            "user_attested_relocated_run_config"
            if relocation_overrides
            else "user_attested_reconstructed_run_config"
        )
    else:
        existing = json.loads(run_config.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"{run_config} must contain one JSON object")
        original_run_config = run_config
        if relocation_overrides:
            existing = apply_path_relocation(
                existing, original_run_config, relocation_overrides
            )
        implementation_attested = (
            "training_implementation_provenance" not in existing
            and args.attest_current_checkout_as_training_implementation
        )
        if implementation_attested:
            existing["training_implementation_provenance"] = (
                training_implementation_provenance(existing)
            )
        missing = required_training_config_fields(existing)
        if missing:
            raise ValueError(
                f"{original_run_config} is incomplete for formal provenance: {missing}. "
                "A relocation can change paths only; otherwise recover a truthful "
                "complete archived config."
            )
        validate_training_config_values(existing)
        if relocation_overrides or implementation_attested:
            filename = (
                "legacy_relocated_run_config.json"
                if relocation_overrides
                else "legacy_run_config.json"
            )
            derived = adapter / filename
            if derived.exists() and not args.overwrite:
                raise FileExistsError(
                    f"{derived} exists; inspect it or pass --overwrite explicitly"
                )
            temporary = adapter / f"{filename}.in_progress"
            temporary.write_text(
                json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(derived)
            run_config = derived
            source = (
                "user_attested_relocated_run_config"
                if relocation_overrides
                else "user_attested_reconstructed_run_config"
            )
    payload = write_policy_manifest(adapter, run_config, source=source)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
