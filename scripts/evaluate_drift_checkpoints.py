#!/usr/bin/env python3
"""Plan/run full-validation checkpoint diagnostics for legacy DPO / S-DPO.

Default is a dry-run plan: no GPU/model is loaded and no checkpoint is changed.
--execute serially binds missing provenance and invokes the existing inference.py.
Only real checkpoint-N states are used; legacy final_adapter is best-selected,
not necessarily the last optimizer step. Intermediate v2 binding is unsupported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_hash(adapter: Path) -> str:
    """Match data.peft_adapter_provenance without importing torch/transformers."""
    config = adapter / "adapter_config.json"
    read_json(config)
    files = [config, *sorted(p for p in adapter.glob("adapter_model*") if p.is_file())]
    if not any(p.name.endswith((".safetensors", ".bin")) and p.stat().st_size > 0 for p in files[1:]):
        raise ValueError(f"No nonempty PEFT weights in {adapter}")
    if (adapter / "dehall_v2_state.json").exists():
        raise ValueError("Intermediate v2 checkpoints require a separate diagnostic provenance protocol")
    entries = [{"name": p.name, "size_bytes": p.stat().st_size, "sha256": file_hash(p)} for p in files]
    return hashlib.sha256(json.dumps(entries, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def resolve_archived(raw: str, project: Path) -> Path:
    value = Path(raw).expanduser()
    return (value if value.is_absolute() else project / value).resolve()


def integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
        raise ValueError(f"{label} must be an integer")
    return int(value)


def select_checkpoints(checkpoints: list[dict], maximum: int) -> list[dict]:
    """Nearest saved steps to uniform optimizer-step targets, always first/last."""
    if maximum < 2:
        raise ValueError("max_checkpoints must be >=2 to retain first and last saved checkpoints")
    if len(checkpoints) <= maximum:
        return checkpoints
    low, high = checkpoints[0]["step"], checkpoints[-1]["step"]
    selected = {0, len(checkpoints) - 1}
    for index in range(1, maximum - 1):
        target = low + (high - low) * index / (maximum - 1)
        available = [i for i in range(len(checkpoints)) if i not in selected]
        selected.add(min(available, key=lambda i: (abs(checkpoints[i]["step"] - target), checkpoints[i]["step"])))
    return [checkpoints[index] for index in sorted(selected)]


def manifest_binding(adapter: Path, config: Path | None) -> list[str] | None:
    manifest_file = adapter / "policy_manifest.json"
    if manifest_file.exists():
        manifest = read_json(manifest_file)
        if manifest.get("policy_manifest_schema_version") != 3 or manifest.get("completed") is not True:
            raise ValueError(f"Existing manifest is not completed schema v3; inspect manually: {manifest_file}")
        if manifest.get("adapter_content_sha256") != adapter_hash(adapter):
            raise ValueError(f"Existing manifest does not match adapter weights: {adapter}")
        if config is not None and manifest.get("run_config_sha256") != file_hash(config):
            raise ValueError(f"Existing checkpoint manifest disagrees with the run config: {adapter}")
        return None
    if config is None:
        choices = [adapter / "run_config.json", adapter.parent / "run_config.json"]
        config = next((p for p in choices if p.is_file()), None)
        if config is None:
            raise FileNotFoundError(f"SFT manifest missing and no SFT run_config found beside {adapter}")
    return [sys.executable, "-u", "-m", "scripts.bind_policy_manifest", "--adapter_path", str(adapter), "--run_config", str(config)]


def inference_command(point: dict, settings: dict, project: Path) -> list[str]:
    command = [sys.executable, "-u", str(project / "inference.py"),
               "--model_name", settings["model_name"], "--adapter_path", point["adapter_path"],
               "--artifact_dir", settings["artifact_dir"], "--output_dir", point["eval_dir"],
               "--split", "validation", "--tasks", *settings["tasks"],
               "--ks", "1", "3", "5", "10", "--beta", str(settings["beta"]),
               "--score_batching", "prompt_slate", "--score_batch_size", "20",
               "--cutoff_len", "2048", "--max_prompt_length", "1536", "--max_response_length", "256",
               "--max_new_tokens", "256", "--diagnostic_micro_batch_size", "1",
               "--temperature", "1.0", "--top_p", "0.9", "--bootstrap_samples", str(settings["bootstrap_samples"]),
               "--seed", str(settings["seed"]), "--max_samples", "0", "--load_in_4bit"]
    if point["step"] > 0:
        command.extend(["--reference_adapter_path", settings["sft_adapter"]])
    return command


def build_plan(args: argparse.Namespace, project: Path = PROJECT) -> dict:
    run = Path(args.run_dir).expanduser().resolve()
    sft = Path(args.sft_adapter).expanduser().resolve()
    model = Path(args.model_name).expanduser().resolve()
    artifact = Path(args.artifact_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    bootstrap_samples = integer(getattr(args, "bootstrap_samples", 10000), "bootstrap_samples")
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be >=100; lower counts are not this diagnostic protocol")
    raw_sft_eval = getattr(args, "sft_eval_dir", "")
    sft_eval = Path(raw_sft_eval).expanduser().resolve() if raw_sft_eval else None
    if not model.is_dir():
        raise FileNotFoundError(model)
    for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json"):
        if not (artifact / name).is_file():
            raise FileNotFoundError(artifact / name)
    config_path = run / "run_config.json"
    config_sha256 = file_hash(config_path)
    config = read_json(config_path)
    if integer(config.get("objective_schema_version", 1), "objective_schema_version") != 1:
        raise ValueError("This runner supports LEGACY DPO/S-DPO only; intermediate v2 manifests are final-state bound")
    if config.get("support_source", "none") != "none" or any(float(config.get(k, 0)) != 0 for k in ("lambda_support", "lambda_nll", "lambda_floor")):
        raise ValueError("This runner is restricted to plain legacy DPO/S-DPO, not DeHall or auxiliary-loss arms")
    if integer(config.get("neg_num"), "training neg_num") < 1:
        raise ValueError("Legacy preference training must record neg_num>=1")
    seed = integer(config.get("seed"), "training seed")
    if seed != args.seed:
        raise ValueError("--seed must equal the archived training seed; evaluation seed is not a new training seed")
    beta = float(config.get("beta", 0))
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Archived beta must be positive and finite")
    for key, actual in (("sft_adapter", sft), ("model_name", model), ("artifact_dir", artifact)):
        if not str(config.get(key, "")).strip() or resolve_archived(config[key], project) != actual:
            raise ValueError(f"{key} differs from archived training input; relocate provenance explicitly before this diagnostic")
    for key, expected in (("cutoff_len", 2048), ("max_prompt_length", 1536), ("max_response_length", 256)):
        if config.get(key) != expected:
            raise ValueError(f"Archived {key} differs from this runner's fixed protocol ({expected})")
    if config.get("load_in_4bit") is not True:
        raise ValueError("This runner's fixed scoring protocol requires archived load_in_4bit=true")
    tasks = [task for task in ("ranking", "greedy", "sample10") if task in args.tasks]
    if not {"ranking", "greedy"}.issubset(tasks):
        raise ValueError("Both ranking and greedy are required; sample10 is optional")
    checkpoints = []
    for path in run.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if not path.is_dir() or match is None:
            continue
        if path.is_symlink():
            raise ValueError(f"Checkpoint aliases are not immutable saved-step identities: {path}")
        step = int(match.group(1))
        state_path = path / "trainer_state.json"
        state_sha256 = file_hash(state_path)
        state = read_json(state_path)
        if step <= 0 or integer(state.get("global_step"), "checkpoint global_step") != step:
            raise ValueError(f"Checkpoint directory step disagrees with its trainer_state: {path}")
        epoch = state.get("epoch")
        if epoch is not None and (isinstance(epoch, bool) or not isinstance(epoch, (int, float)) or not math.isfinite(epoch) or epoch < 0):
            raise ValueError(f"Invalid checkpoint epoch: {path}")
        checkpoints.append({"step": step, "epoch": epoch, "adapter_path": str(path),
                            "adapter_sha256": adapter_hash(path), "trainer_state_sha256": state_sha256})
        if file_hash(state_path) != state_sha256:
            raise ValueError(f"Checkpoint trainer_state changed while planning: {path}")
    checkpoints.sort(key=lambda p: p["step"])
    if not checkpoints:
        raise FileNotFoundError("No complete checkpoint-N directories; final_adapter alone cannot reconstruct a training trajectory")
    if len(checkpoints) < 2:
        raise ValueError("A drift trajectory needs at least TWO saved training checkpoints plus measured SFT step0")
    if len({p["step"] for p in checkpoints}) != len(checkpoints):
        raise ValueError("Duplicate saved optimizer-step identities")
    selected = select_checkpoints(checkpoints, args.max_checkpoints)
    settings = {"model_name": str(model), "artifact_dir": str(artifact), "sft_adapter": str(sft),
                "seed": args.seed, "beta": beta, "tasks": tasks, "split": "validation", "max_samples": 0,
                "score_batching": "prompt_slate", "score_batch_size": 20, "cutoff_len": 2048,
                "max_prompt_length": 1536, "max_response_length": 256, "max_new_tokens": 256,
                "load_in_4bit": True, "temperature": 1.0, "top_p": 0.9, "ks": [1, 3, 5, 10],
                "bootstrap_samples": bootstrap_samples, "diagnostic_micro_batch_size": 1}
    settings["artifact_file_sha256"] = {name: file_hash(artifact / name) for name in (
        "train.jsonl", "validation.jsonl", "catalog.json", "manifest.json")}
    if (artifact / "test.jsonl").is_file():
        settings["artifact_file_sha256"]["test.jsonl"] = file_hash(artifact / "test.jsonl")
    points = [{"step": 0, "epoch": 0.0, "adapter_path": str(sft), "adapter_sha256": adapter_hash(sft),
               "trainer_state_sha256": None, "initialization": "SFT initialization of preference optimization"}, *selected]
    snapshot = config.get("training_input_snapshot")
    if snapshot is not None:
        if not isinstance(snapshot, dict):
            raise ValueError("Archived training_input_snapshot must be an object")
        archived_artifacts = snapshot.get("artifact_content_sha256", {})
        for key, filename in (("train", "train.jsonl"), ("validation", "validation.jsonl"),
                              ("catalog", "catalog.json"), ("manifest", "manifest.json")):
            if archived_artifacts.get(key) != settings["artifact_file_sha256"][filename]:
                raise ValueError(f"Archived process-start training_input_snapshot {key} no longer matches")
        if "test" in archived_artifacts and archived_artifacts["test"] != settings["artifact_file_sha256"].get("test.jsonl"):
            raise ValueError("Archived process-start training_input_snapshot test no longer matches")
        initial_sft = snapshot.get("input_adapters", {}).get("sft_adapter", {})
        if initial_sft.get("adapter_content_sha256") != points[0]["adapter_sha256"]:
            raise ValueError("Archived process-start SFT initialization no longer matches")
    for point in points:
        point["status"] = "planned"
        point["eval_dir"] = str(output / f"step_{point['step']:08d}")
        point["binding_command"] = manifest_binding(Path(point["adapter_path"]), config_path if point["step"] else None)
        point["inference_command"] = inference_command(point, settings, project)
        if point["step"] == 0 and sft_eval is not None:
            point["eval_dir"] = str(sft_eval)
            point["external_reuse"] = True
            validate_reused_sft(point, settings)
            point["status"] = "completed"
            point["binding_command"] = None
            point["inference_command"] = None
            point["reused_metadata_sha256"] = completed_metadata_hashes(point, settings)
    training_metadata = {key: config.get(key) for key in (
        "batch_size", "gradient_accumulation_steps", "num_train_epochs")}
    for key in ("batch_size", "gradient_accumulation_steps"):
        if training_metadata[key] is not None and integer(training_metadata[key], key) <= 0:
            raise ValueError(f"Archived {key} must be positive")
    epochs = training_metadata["num_train_epochs"]
    if epochs is not None and (isinstance(epochs, bool) or not isinstance(epochs, (int, float))
                               or not math.isfinite(epochs) or epochs <= 0):
        raise ValueError("Archived num_train_epochs must be positive and finite")
    training_metadata["effective_batch_size_per_device"] = (
        training_metadata["batch_size"] * training_metadata["gradient_accumulation_steps"]
        if all(training_metadata[key] is not None for key in ("batch_size", "gradient_accumulation_steps"))
        else None)
    training_metadata["source"] = "archived run_config.json; missing values are not inferred"
    if file_hash(config_path) != config_sha256:
        raise ValueError("Training run_config changed while planning")
    return {"schema_version": 1, "run_dir": str(run), "sft_adapter": str(sft),
            "method": "DPO" if config["neg_num"] == 1 else "S-DPO", "training_neg_num": config["neg_num"],
            "run_config_sha256": config_sha256, "subset": False, "settings": settings,
            "training_metadata": training_metadata,
            "training_input_snapshot_status": (
                "recorded artifact/SFT content verified" if snapshot is not None
                else "not archived; current hashes must not be mistaken for process-start evidence"),
            "selection": "nearest available optimizer steps to uniform targets, preserving first/last; no performance selection",
            "available_checkpoint_steps": [p["step"] for p in checkpoints], "points": points,
            "note": ("Step0 means measured SFT initialization, not an assumed zero-valued metric. "
                     "final_adapter excluded because legacy training reloads best eval_loss checkpoint. "
                     "Saved checkpoint epochs are metadata; no missing steps/epochs are interpolated. "
                     "Optimizer-step spacing is not necessarily comparable across different effective batch sizes. "
                     "External SFT evaluations are read-only, exact-protocol reuse; bootstrap count is part of the protocol.")}


def validate_completed(point: dict, settings: dict) -> None:
    directory = Path(point["eval_dir"])
    status = read_json(directory / "inference_status.json")
    if status.get("completed") is not True or status.get("status") != "completed" or status.get("dry_run") is not False:
        raise ValueError(f"Existing output is incomplete; use a NEW output root, do not overwrite: {directory}")
    actual = status.get("arguments", {})
    paths = {"model_name": settings["model_name"], "adapter_path": point["adapter_path"],
             "artifact_dir": settings["artifact_dir"], "output_dir": point["eval_dir"]}
    expected_reference = settings["sft_adapter"] if point["step"] else ""
    if (actual.get("reference_adapter_path") or "") != expected_reference:
        raise ValueError(f"Completed evaluation uses a different reference: {directory}")
    for key, value in paths.items():
        if Path(actual.get(key, "")).expanduser().resolve() != Path(value).resolve():
            raise ValueError(f"Completed evaluation {key} mismatch: {directory}")
    for key in ("seed", "beta", "split", "max_samples", "score_batching", "score_batch_size", "cutoff_len",
                "max_prompt_length", "max_response_length", "max_new_tokens", "load_in_4bit", "temperature", "top_p",
                "ks", "bootstrap_samples", "diagnostic_micro_batch_size"):
        if actual.get(key) != settings[key]:
            raise ValueError(f"Completed evaluation {key} mismatch: {directory}")
    if status.get("tasks") != settings["tasks"]:
        raise ValueError(f"Completed evaluation task mismatch: {directory}")
    for task in settings["tasks"]:
        suffix = "candidate_ranking" if task == "ranking" else task
        metrics = read_json(directory / f"validation_{suffix}" / "metrics.json")
        if metrics.get("formal_evaluation_eligible") is not True:
            raise ValueError(f"Checkpoint metrics are not full formal validation: {directory}")
        if metrics.get("policy_adapter_sha256") != point["adapter_sha256"]:
            raise ValueError(f"Checkpoint metric adapter hash mismatch: {directory}")
        for key, filename in (("split_sha256", "validation.jsonl"), ("catalog_sha256", "catalog.json")):
            if metrics.get(key) != settings["artifact_file_sha256"][filename]:
                raise ValueError(f"Checkpoint metrics {key} disagrees with the frozen diagnostic input: {directory}")


def completed_metadata_hashes(point: dict, settings: dict) -> dict[str, str]:
    directory = Path(point["eval_dir"])
    names = ["inference_status.json", *[
        f"validation_{'candidate_ranking' if task == 'ranking' else task}/metrics.json"
        for task in settings["tasks"]]]
    return {name: file_hash(directory / name) for name in names}


def validate_reused_sft(point: dict, settings: dict) -> None:
    """An external baseline is already measured evidence, never a new work target."""
    if point["step"] != 0 or Path(point["adapter_path"]).resolve() != Path(settings["sft_adapter"]).resolve():
        raise ValueError("External evaluation reuse is restricted to the SFT step0")
    validate_completed(point, settings)
    adapter = Path(point["adapter_path"])
    if manifest_binding(adapter, None) is not None:
        raise ValueError("Externally reused SFT must already have a completed bound policy manifest")
    manifest_path = adapter / "policy_manifest.json"
    manifest = read_json(manifest_path)
    config_hash = manifest.get("run_config_sha256")
    candidates = [adapter / "run_config.json", adapter.parent / "run_config.json"]
    if manifest.get("run_config_path"):
        candidates.append(Path(manifest["run_config_path"]).expanduser())
    if not config_hash or not any(p.is_file() and file_hash(p) == config_hash for p in candidates):
        raise ValueError("Externally reused SFT manifest must match an available archived run_config")
    directory = Path(point["eval_dir"])
    arguments = read_json(directory / "inference_status.json")["arguments"]
    for key, expected in (("generation_return_batch_size", 0), ("top_k", None),
                          ("catalog", ""), ("catalog_scope", ""), ("adjudications", "")):
        if arguments.get(key, expected) != expected:
            raise ValueError(f"Externally reused SFT {key} differs from this diagnostic protocol")
    with (Path(settings["artifact_dir"]) / "validation.jsonl").open(encoding="utf-8") as handle:
        n_full = sum(bool(line.strip()) for line in handle)
    for task in settings["tasks"]:
        suffix = "candidate_ranking" if task == "ranking" else task
        metrics = read_json(directory / f"validation_{suffix}" / "metrics.json")
        provenance = metrics.get("policy_training_run_provenance", {})
        if (not isinstance(provenance, dict) or provenance.get("checkpoint_binding_verified") is not True
                or provenance.get("sha256") != config_hash
                or provenance.get("policy_manifest_sha256") != file_hash(manifest_path)):
            raise ValueError("Externally reused SFT metrics lack matching verified training/manifest provenance")
        if metrics.get("manifest_sha256") != settings["artifact_file_sha256"]["manifest.json"]:
            raise ValueError("Externally reused SFT artifact manifest hash mismatch")
        if (n_full <= 0 or metrics.get("n_full_split_examples") != n_full
                or metrics.get("n_evaluated_examples") != n_full
                or metrics.get("split") != "validation"):
            raise ValueError("Externally reused SFT must contain the measured full validation split")
    previous_hashes = point.get("reused_metadata_sha256")
    if previous_hashes is not None and previous_hashes != completed_metadata_hashes(point, settings):
        raise ValueError("Externally reused SFT evaluation metadata changed after planning")


def validate_plan_inputs(plan: dict) -> None:
    """Catch concurrent training/replacement instead of binding stale provenance."""
    if file_hash(Path(plan["run_dir"]) / "run_config.json") != plan["run_config_sha256"]:
        raise ValueError("Training run_config changed after planning")
    for name, expected in plan["settings"]["artifact_file_sha256"].items():
        if file_hash(Path(plan["settings"]["artifact_dir"]) / name) != expected:
            raise ValueError(f"Training/evaluation artifact {name} changed after planning")
    for point in plan["points"]:
        adapter = Path(point["adapter_path"])
        if adapter_hash(adapter) != point["adapter_sha256"]:
            raise ValueError("Adapter changed after planning")
        if point["step"] > 0:
            if (adapter.name != f"checkpoint-{point['step']}"
                    or file_hash(adapter / "trainer_state.json") != point["trainer_state_sha256"]):
                raise ValueError("Checkpoint identity/trainer_state changed after planning")
        if point.get("external_reuse"):
            validate_reused_sft(point, plan["settings"])


def save_plan(path: Path, plan: dict) -> None:
    temporary = path.with_suffix(".json.in_progress")
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_plan(plan: dict, output: Path, execute: bool, gpu: str, project: Path = PROJECT) -> None:
    validate_plan_inputs(plan)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "checkpoint_trajectory.json"
    if path.exists():
        old = read_json(path)
        for key in ("run_dir", "sft_adapter", "run_config_sha256", "settings"):
            if old.get(key) != plan[key]:
                raise ValueError(f"Output plan {key} changed; choose a new output directory")
        old_identity = [(p["step"], p["adapter_sha256"], p.get("trainer_state_sha256"), p["eval_dir"],
                         p.get("external_reuse", False), p.get("reused_metadata_sha256")) for p in old["points"]]
        identity = [(p["step"], p["adapter_sha256"], p.get("trainer_state_sha256"), p["eval_dir"],
                     p.get("external_reuse", False), p.get("reused_metadata_sha256")) for p in plan["points"]]
        if old_identity != identity:
            raise ValueError("Saved checkpoint selection/content changed; choose a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Output directory already contains unrelated files; choose a new output directory")
    for point in plan["points"]:
        directory = Path(point["eval_dir"])
        if point.get("external_reuse"):
            validate_reused_sft(point, plan["settings"])
            point["status"] = "completed"
            continue
        if directory.exists():
            validate_completed(point, plan["settings"])
            point["status"] = "completed"
    save_plan(path, plan)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for point in plan["points"]:
        if point["status"] == "completed":
            print(f"Reusing verified step {point['step']}: {point['eval_dir']}", flush=True)
            continue
        print(f"\nPreference optimizer step {point['step']}", flush=True)
        for command in (point["binding_command"], point["inference_command"]):
            if command:
                print(shlex.join(command), flush=True)
        if not execute:
            continue
        point["status"] = "running"
        save_plan(path, plan)
        log_dir = output / "logs"
        log_dir.mkdir(exist_ok=True)
        try:
            validate_plan_inputs(plan)
            for name, command in (("bind", point["binding_command"]), ("inference", point["inference_command"])):
                if command is None:
                    continue
                with (log_dir / f"step_{point['step']:08d}_{name}.log").open("a", encoding="utf-8") as handle:
                    subprocess.run(command, cwd=project, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            validate_plan_inputs(plan)
            validate_completed(point, plan["settings"])
            point["status"] = "completed"
        except BaseException as error:
            point["status"] = "failed"
            point["error"] = f"{type(error).__name__}: {error}"
            save_plan(path, plan)
            raise
        save_plan(path, plan)
    print(f"\n{'Completed' if execute else 'Dry-run plan saved'}: {path}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name in ("run_dir", "sft_adapter", "model_name", "artifact_dir", "output_dir"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--max_checkpoints", type=int, default=4, help="Saved checkpoints, plus the shared SFT step0")
    parser.add_argument("--bootstrap_samples", type=int, default=10000,
                        help="Bootstrap resamples (>=100); must match any reused SFT evaluation")
    parser.add_argument("--sft_eval_dir", default="",
                        help="Reuse an already-completed identical-protocol SFT evaluation read-only; never overwrite or infer it")
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--tasks", nargs="+", choices=("ranking", "greedy", "sample10"), default=["ranking", "greedy"])
    parser.add_argument("--execute", action="store_true", help="Run sequentially; omission only saves/prints the plan")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    plan = build_plan(args)
    run_plan(plan, Path(args.output_dir).expanduser().resolve(), args.execute, args.gpu)


if __name__ == "__main__":
    main()
