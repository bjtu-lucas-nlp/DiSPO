#!/usr/bin/env python3
"""One-command inference and evaluation for recommendation and hallucination.

This is the user-facing entry point.  It intentionally delegates metric math to
the audited ranking/generation evaluators instead of maintaining a second copy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Sequence
import uuid


CORE_TASK_ORDER = ("ranking", "greedy", "sample10", "beam10")
TASK_ORDER = (*CORE_TASK_ORDER, "sample100")
TASK_ALIASES = {
    "main": ("ranking", "greedy", "sample10"),
    # Keep the expensive sample-100 diagnostic opt-in rather than silently
    # adding it to every historical `--tasks all` invocation.
    "all": CORE_TASK_ORDER,
}
GENERATION_PROTOCOLS = {
    "greedy": {
        "decode_mode": "free",
        "num_beams": 1,
        "num_return_sequences": 1,
        "expected_protocol": "free_greedy",
    },
    "sample10": {
        "decode_mode": "sample",
        "num_beams": 1,
        "num_return_sequences": 10,
        "expected_protocol": "nucleus_sample10",
    },
    "beam10": {
        "decode_mode": "free",
        "num_beams": 10,
        "num_return_sequences": 10,
        "expected_protocol": "free_beam10",
    },
    "sample100": {
        "decode_mode": "sample",
        "num_beams": 1,
        "num_return_sequences": 100,
        "expected_protocol": "ancestral_sample100",
        "ancestral_sampling": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run candidate ranking and free-generation hallucination evaluation "
            "from one command."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=(*TASK_ORDER, *TASK_ALIASES),
        default=["main"],
        help=(
            "main = ranking+greedy+sample10; all additionally runs beam10. "
            "sample100 is an explicit, expensive ancestral-sampling diagnostic."
        ),
    )
    parser.add_argument(
        "--reference_adapter_path",
        default="",
        help="Optional frozen SFT reference for implicit-reward diagnostics.",
    )
    parser.add_argument(
        "--policy_run_config",
        default="",
        help="Optional explicit manifest-bound run_config for a legacy checkpoint.",
    )
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--max_prompt_length", type=int, default=1536)
    parser.add_argument("--max_response_length", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--generation_return_batch_size",
        type=int,
        default=0,
        help="Sampling returns per model.generate call; use 10 for sample100 on smaller GPUs.",
    )
    parser.add_argument("--score_batch_size", type=int, default=4)
    parser.add_argument(
        "--score_batching",
        choices=("flat", "prompt_slate"),
        default="flat",
        help="Use prompt_slate for exact prompt-slate mass calibration.",
    )
    parser.add_argument("--diagnostic_micro_batch_size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help=(
            "Sampling top-k cutoff. sample100 requires --temperature 1 "
            "--top_p 1 --top_k 0 so draws follow the full policy distribution."
        ),
    )
    parser.add_argument("--bootstrap_samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1958)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="0 evaluates the full split; a positive value is smoke-only.",
    )
    parser.add_argument(
        "--catalog",
        default="",
        help="Defaults to ARTIFACT_DIR/catalog.json.",
    )
    parser.add_argument(
        "--catalog_scope",
        default="",
        help="Required only when --catalog points to a different catalog file.",
    )
    parser.add_argument("--adjudications", default="")
    parser.add_argument(
        "--load_in_4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate inputs and print commands without loading the model.",
    )
    return parser.parse_args()


def expand_tasks(raw_tasks: Sequence[str]) -> list[str]:
    requested: set[str] = set()
    for raw in raw_tasks:
        if raw in TASK_ALIASES:
            requested.update(TASK_ALIASES[raw])
        elif raw in TASK_ORDER:
            requested.add(raw)
        else:
            raise ValueError(f"Unknown task: {raw}")
    return [task for task in TASK_ORDER if task in requested]


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def validate_inputs(args: argparse.Namespace, tasks: Sequence[str]) -> dict[str, Path]:
    if not tasks:
        raise ValueError("At least one inference task is required")
    if args.max_samples < 0:
        raise ValueError("max_samples must be non-negative; 0 means the full split")
    if any(k <= 0 for k in args.ks) or len(args.ks) != len(set(args.ks)):
        raise ValueError("ks must contain distinct positive integers")
    if args.beta <= 0 or args.score_batch_size <= 0:
        raise ValueError("beta and score_batch_size must be positive")
    if args.bootstrap_samples <= 0 or args.diagnostic_micro_batch_size <= 0:
        raise ValueError("bootstrap_samples and diagnostic_micro_batch_size must be positive")
    if args.generation_return_batch_size < 0:
        raise ValueError("generation_return_batch_size must be non-negative")
    if args.max_prompt_length + args.max_response_length > args.cutoff_len:
        raise ValueError("max_prompt_length + max_response_length exceeds cutoff_len")
    if args.max_new_tokens <= 0 or args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("Invalid generation length/temperature/top_p")
    if args.top_k is not None and args.top_k < 0:
        raise ValueError("top_k must be non-negative when specified")
    if "sample100" in tasks and not (
        args.temperature == 1.0 and args.top_p == 1.0 and args.top_k == 0
    ):
        raise ValueError(
            "sample100 is the theory-alignment diagnostic and requires exactly "
            "--temperature 1.0 --top_p 1.0 --top_k 0"
        )

    model = Path(args.model_name).expanduser().resolve()
    adapter = Path(args.adapter_path).expanduser().resolve()
    artifact = Path(args.artifact_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not model.is_dir():
        raise FileNotFoundError(f"Local base model directory is missing: {model}")
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter is missing adapter_config.json: {adapter}")
    policy_manifest_path = adapter / "policy_manifest.json"
    if not policy_manifest_path.is_file():
        raise FileNotFoundError(
            "Adapter is missing policy_manifest.json. Bind it once with: "
            f"python3 -m scripts.bind_policy_manifest --adapter_path {shlex.quote(str(adapter))}"
        )
    policy_manifest = _json_object(policy_manifest_path)
    if int(policy_manifest.get("policy_manifest_schema_version", 0) or 0) != 3:
        raise ValueError(
            "Formal inference requires policy_manifest schema v3. Rebind this adapter "
            "with scripts.bind_policy_manifest --overwrite."
        )
    required_artifacts = [
        artifact / "train.jsonl",
        artifact / "validation.jsonl",
        artifact / "catalog.json",
        artifact / "manifest.json",
    ]
    if args.split == "test":
        required_artifacts.append(artifact / "test.jsonl")
    missing = [str(path) for path in required_artifacts if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Frozen artifact files are missing: {missing}")

    reference = None
    if args.reference_adapter_path:
        reference = Path(args.reference_adapter_path).expanduser().resolve()
        for name in ("adapter_config.json", "policy_manifest.json"):
            if not (reference / name).is_file():
                raise FileNotFoundError(f"SFT reference is missing {name}: {reference}")
        reference_manifest = _json_object(reference / "policy_manifest.json")
        if int(
            reference_manifest.get("policy_manifest_schema_version", 0) or 0
        ) != 3:
            raise ValueError("SFT reference requires policy_manifest schema v3")
    policy_run_config = None
    if args.policy_run_config:
        policy_run_config = Path(args.policy_run_config).expanduser().resolve()
        if not policy_run_config.is_file():
            raise FileNotFoundError(policy_run_config)

    default_catalog = (artifact / "catalog.json").resolve()
    catalog = (
        Path(args.catalog).expanduser().resolve() if args.catalog else default_catalog
    )
    if not catalog.is_file():
        raise FileNotFoundError(catalog)
    if catalog != default_catalog and not args.catalog_scope.strip():
        raise ValueError("A different --catalog requires an explicit --catalog_scope")
    adjudications = None
    if args.adjudications:
        adjudications = Path(args.adjudications).expanduser().resolve()
        if not adjudications.is_file():
            raise FileNotFoundError(adjudications)
    output.mkdir(parents=True, exist_ok=True)
    return {
        "model": model,
        "adapter": adapter,
        "artifact": artifact,
        "output": output,
        "catalog": catalog,
        **({"reference": reference} if reference is not None else {}),
        **(
            {"policy_run_config": policy_run_config}
            if policy_run_config is not None
            else {}
        ),
        **({"adjudications": adjudications} if adjudications is not None else {}),
    }


def _bool_flag(enabled: bool, name: str) -> str:
    return f"--{name}" if enabled else f"--no-{name}"


def ranking_command(args: argparse.Namespace, paths: dict[str, Path]) -> tuple[list[str], Path]:
    result_dir = paths["output"] / f"{args.split}_candidate_ranking"
    result_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.evaluate_ranking",
        "--model_name",
        str(paths["model"]),
        "--adapter_path",
        str(paths["adapter"]),
        "--artifact_dir",
        str(paths["artifact"]),
        "--split",
        args.split,
        "--output_dir",
        str(result_dir),
        "--ks",
        *[str(k) for k in args.ks],
        "--beta",
        str(args.beta),
        "--cutoff_len",
        str(args.cutoff_len),
        "--max_prompt_length",
        str(args.max_prompt_length),
        "--max_response_length",
        str(args.max_response_length),
        "--score_batch_size",
        str(args.score_batch_size),
        "--score_batching",
        str(args.score_batching),
        "--bootstrap_samples",
        str(args.bootstrap_samples),
        "--seed",
        str(args.seed),
        "--max_samples",
        str(args.max_samples),
        _bool_flag(args.load_in_4bit, "load_in_4bit"),
    ]
    if "policy_run_config" in paths:
        command.extend(["--policy_run_config", str(paths["policy_run_config"])])
    if "reference" in paths:
        command.extend(["--reference_adapter_path", str(paths["reference"])])
    if args.max_samples > 0:
        command.append("--allow_smoke_subset")
    return command, result_dir


def generation_commands(
    task: str, args: argparse.Namespace, paths: dict[str, Path]
) -> tuple[list[str], list[str], Path]:
    protocol = GENERATION_PROTOCOLS[task]
    result_dir = paths["output"] / f"{args.split}_{task}"
    result_dir.mkdir(parents=True, exist_ok=True)
    predictions = result_dir / "predictions.jsonl"
    generate = [
        sys.executable,
        "-u",
        "-m",
        "scripts.generate",
        "--model_name",
        str(paths["model"]),
        "--adapter_path",
        str(paths["adapter"]),
        "--artifact_dir",
        str(paths["artifact"]),
        "--split",
        args.split,
        "--output_jsonl",
        str(predictions),
        "--decode_mode",
        str(protocol["decode_mode"]),
        "--num_beams",
        str(protocol["num_beams"]),
        "--num_return_sequences",
        str(protocol["num_return_sequences"]),
        "--generation_return_batch_size",
        str(args.generation_return_batch_size),
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--max_prompt_length",
        str(args.max_prompt_length),
        "--diagnostic_micro_batch_size",
        str(args.diagnostic_micro_batch_size),
        "--seed",
        str(args.seed),
        "--max_samples",
        str(args.max_samples),
        _bool_flag(args.load_in_4bit, "load_in_4bit"),
    ]
    if args.top_k is not None:
        generate.extend(["--top_k", str(args.top_k)])
    if protocol.get("ancestral_sampling"):
        generate.append("--ancestral_sampling")
    if "policy_run_config" in paths:
        generate.extend(["--policy_run_config", str(paths["policy_run_config"])])
    if args.max_samples > 0:
        generate.append("--allow_smoke_subset")

    evaluate = [
        sys.executable,
        "-u",
        "-m",
        "scripts.evaluate",
        "--predictions",
        str(predictions),
        "--catalog",
        str(paths["catalog"]),
        "--artifact_dir",
        str(paths["artifact"]),
        "--output_dir",
        str(result_dir),
        "--top_k",
        str(protocol["num_return_sequences"]),
        "--expected_protocol",
        str(protocol["expected_protocol"]),
        "--bootstrap_samples",
        str(args.bootstrap_samples),
        "--seed",
        str(args.seed),
    ]
    default_catalog = (paths["artifact"] / "catalog.json").resolve()
    if paths["catalog"] != default_catalog:
        evaluate.extend(
            ["--allow_catalog_mismatch", "--catalog_scope", args.catalog_scope]
        )
    if "adjudications" in paths:
        evaluate.extend(["--adjudications", str(paths["adjudications"])])
    return generate, evaluate, result_dir


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".in_progress")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def run_command(command: Sequence[str], log_path: Path, dry_run: bool) -> None:
    print(f"\n$ {shlex.join(command)}", flush=True)
    print(f"log: {log_path}", flush=True)
    if dry_run:
        return
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=os.environ.copy(),
        )
        if process.stdout is None:
            raise RuntimeError("Failed to capture subprocess output")
        for line in process.stdout:
            print(line, end="", flush=True)
            log_handle.write(line)
            log_handle.flush()
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, list(command))


def main() -> None:
    args = parse_args()
    tasks = expand_tasks(args.tasks)
    if not str(args.output_dir).strip():
        raise ValueError("output_dir expanded to an empty string")
    initial_output = Path(args.output_dir).expanduser().resolve()
    initial_output.mkdir(parents=True, exist_ok=True)
    status_path = initial_output / "inference_status.json"
    status: dict[str, Any] = {
        "schema_version": 1,
        "invocation_id": str(uuid.uuid4()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed": False,
        "status": "validating_inputs",
        "dry_run": bool(args.dry_run),
        "tasks": tasks,
        "arguments": vars(args),
        "resolved_paths": {"output": str(initial_output)},
        "steps": [],
    }
    _write_json_atomic(status_path, status)
    try:
        paths = validate_inputs(args, tasks)
        status["resolved_paths"] = {
            key: str(value) for key, value in paths.items()
        }
        status["status"] = "running"
        _write_json_atomic(status_path, status)
        project_dir = Path(__file__).resolve().parent
        os.chdir(project_dir)
        for task in tasks:
            if task == "ranking":
                command, result_dir = ranking_command(args, paths)
                step_name = "ranking"
                status["steps"].append(
                    {"name": step_name, "command": command, "status": "running"}
                )
                _write_json_atomic(status_path, status)
                run_command(command, result_dir / "inference.log", args.dry_run)
                status["steps"][-1]["status"] = (
                    "dry_run" if args.dry_run else "completed"
                )
                _write_json_atomic(status_path, status)
                continue

            generate, evaluate, result_dir = generation_commands(task, args, paths)
            for suffix, command in (("generate", generate), ("evaluate", evaluate)):
                step_name = f"{task}_{suffix}"
                status["steps"].append(
                    {"name": step_name, "command": command, "status": "running"}
                )
                _write_json_atomic(status_path, status)
                run_command(
                    command,
                    result_dir / f"{suffix}.log",
                    args.dry_run,
                )
                status["steps"][-1]["status"] = (
                    "dry_run" if args.dry_run else "completed"
                )
                _write_json_atomic(status_path, status)
        status["completed"] = not args.dry_run
        status["status"] = "dry_run" if args.dry_run else "completed"
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(status_path, status)
    except BaseException as error:
        status["completed"] = False
        status["status"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        status["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if status["steps"] and status["steps"][-1]["status"] == "running":
            status["steps"][-1]["status"] = "failed"
        _write_json_atomic(status_path, status)
        raise

    print("\nInference finished.", flush=True)
    print(f"Results: {paths['output']}", flush=True)
    print(f"Status:  {status_path}", flush=True)


if __name__ == "__main__":
    main()
