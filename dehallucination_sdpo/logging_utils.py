"""Crash-resilient, paper-ready persistence for Hugging Face Trainer metrics."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from transformers import TrainerCallback


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_value(value: Any) -> Any:
    """Convert common scalar/container types to strict JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_value(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _ordered_fields(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    preferred = ["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm"]
    fields: list[str] = []
    present = {str(key) for row in rows for key in row}
    for key in preferred:
        if key in present:
            fields.append(key)
    for row in rows:
        for key in row:
            key = str(key)
            if key not in fields:
                fields.append(key)
    return fields


def export_log_history(
    output_dir: str | Path,
    log_history: Iterable[Mapping[str, Any]],
    *,
    summary: Mapping[str, Any] | None = None,
) -> None:
    """Export Trainer history to lossless JSON plus plotting-friendly CSV."""
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = [{str(key): _json_value(value) for key, value in row.items()} for row in log_history]
    _write_json(output / "log_history.json", rows)
    fields = _ordered_fields(rows)
    with (output / "log_history.csv").open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    if summary is not None:
        _write_json(output / "run_summary.json", summary)


class StructuredLogCallback(TrainerCallback):
    """Append every Trainer log event immediately so interrupted runs remain usable."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.session_id = _utc_now()

    def _append(self, state, event: str, values: Mapping[str, Any] | None = None) -> None:
        if not state.is_world_process_zero:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "event": event,
            "session_id": self.session_id,
            "timestamp_utc": _utc_now(),
            "step": int(state.global_step),
            "epoch": _json_value(state.epoch),
        }
        if values:
            payload.update({str(key): _json_value(value) for key, value in values.items()})
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()

    def on_train_begin(self, args, state, control, **kwargs):
        self._append(
            state,
            "train_begin",
            {"max_steps": state.max_steps, "num_train_epochs": args.num_train_epochs},
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._append(state, "log", logs or {})

    def on_train_end(self, args, state, control, **kwargs):
        self._append(state, "train_end", {"best_metric": state.best_metric})


def save_training_artifacts(output_dir: str | Path, trainer, train_metrics: Mapping[str, Any]) -> None:
    """Save the canonical state, metrics, CSV history, and one compact run summary."""
    if not trainer.is_world_process_zero():
        return
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(output / "trainer_state.json"))
    _write_json(output / "train_metrics.json", dict(train_metrics))
    summary = {
        "completed": True,
        "saved_at_utc": _utc_now(),
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "best_metric": trainer.state.best_metric,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "total_flos": trainer.state.total_flos,
        "train_metrics": dict(train_metrics),
    }
    export_log_history(output, trainer.state.log_history, summary=summary)


__all__ = ["StructuredLogCallback", "export_log_history", "save_training_artifacts"]
