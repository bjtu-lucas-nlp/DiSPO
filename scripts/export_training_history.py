#!/usr/bin/env python3
"""Recover paper-ready CSV/JSON curves from an existing Trainer checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from dehallucination_sdpo.logging_utils import export_log_history


def checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    return int(match.group(1)) if match else -1


def find_state(run_dir: Path, explicit: str) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root_state = run_dir / "trainer_state.json"
    if root_state.is_file():
        return root_state
    checkpoints = sorted(
        (path for path in run_dir.glob("checkpoint-*") if (path / "trainer_state.json").is_file()),
        key=checkpoint_step,
    )
    if not checkpoints:
        raise FileNotFoundError(f"No trainer_state.json under {run_dir}")
    return checkpoints[-1] / "trainer_state.json"


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--trainer_state", default="", help="Optional explicit trainer_state.json")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    state_path = find_state(run_dir, args.trainer_state)
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    history = payload.get("log_history", [])
    if not history:
        raise ValueError(f"No log_history in {state_path}")
    summary = {
        "recovered": True,
        "source_trainer_state": str(state_path),
        "global_step": payload.get("global_step"),
        "epoch": payload.get("epoch"),
        "best_metric": payload.get("best_metric"),
        "best_model_checkpoint": payload.get("best_model_checkpoint"),
        "n_log_records": len(history),
    }
    export_log_history(run_dir, history, summary=summary)
    print(f"Exported {len(history)} records to {run_dir / 'log_history.csv'}")


if __name__ == "__main__":
    main()
