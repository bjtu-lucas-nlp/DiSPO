"""Read persisted training diagnostics without importing a trainer.

No curves are reconstructed from endpoint evaluations or console prose. Records
retain original metric names and genuine optimizer-step/epoch coordinates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


METRIC_MAPPING = {
    "preference_loss": "loss/preference",
    "minimum_preference_margin": "rewards/min_margin",
    "chosen_log_ratio": "displacement/chosen_ratio",
    "chosen_log_probability": "logps/chosen",
    "prefix_support_loss": "support/loss",
    "prefix_support_hazard": "support/hazard",
    "slate_mass": "slate/exact_mass",
    "slate_risk": "slate/exact_risk",
    "slate_mass_nll": "loss/exact_slate_mass",
    "mass_constraint_violation": "slate/constraint_violation",
    "mass_dual_weight": "slate/current_weight",
    "lpr_loss": "loss/rank_lpr",
    "training_slate_accuracy": "rank/pessimistic_hr_at_1",
}
METRIC_NOTES = {
    "rewards/min_margin": (
        "Mean minimum reference-relative reward margin over the training K negatives; "
        "not a common full-slate measure when K differs between methods."
    ),
    "support/hazard": (
        "Training prefixes follow support_source; eval_support metrics use chosen "
        "prefixes, not free generation. Inactive zero-prefix placeholders are excluded."
    ),
    "slate/exact_mass": "Mean exact EOS-inclusive slate mass, not exp(mean log mass).",
    "loss/exact_slate_mass": "Mean negative log exact slate mass in nats.",
    "rank/pessimistic_hr_at_1": (
        "Logged full-slate training diagnostic with pessimistic ties; use inference "
        "metrics for the paper's final policy ranking."
    ),
}
_METADATA = {"event", "session_id", "timestamp_utc"}
_SUPPORT_DIAGNOSTICS = {"support/loss", "support/mass", "support/hazard"}


def _warn(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Corrupt training JSON: {path}: {error}") from error


def _jsonl(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    last = nonempty[-1] if nonempty else -1
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            # Incomplete final append is recoverable; newline-terminated invalid
            # records and any earlier corruption are not silently ignored.
            if index == last and not line.endswith(("\n", "\r")):
                _warn(warnings, f"Ignored truncated final JSONL record at {path}:{index + 1}.")
                break
            raise ValueError(f"Corrupt training JSONL at {path}:{index + 1}: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Training record must be an object: {path}:{index + 1}")
        rows.append(row)
    return rows


def _select_trajectory(rows, warnings):
    """Do not join independent experiments that reused one output directory.

    An explicit train_begin at a positive step identifies a resume point: older
    points beyond it are discarded. A new session without this evidence, a zero
    restart, or decreasing steps starts a new curve rather than a zigzag.
    """
    retained, sessions = [], []
    active_session = None
    last_step = None
    anonymous_index = 0
    for row in rows:
        event = row.get("event", "log")
        if event not in {"train_begin", "log", "train_end"}:
            continue
        session = row.get("session_id")
        session = str(session) if session is not None else None
        step = _number(row.get("step"))
        if step is not None and (step < 0 or not step.is_integer()):
            raise ValueError(f"Training step must be a nonnegative integer: {row.get('step')!r}")
        changed = session is not None and session != active_session
        if event == "train_begin" or changed:
            previous = bool(retained)
            if event == "train_begin" and step is not None and step > 0:
                retained = [r for r in retained if (_number(r.get("step")) or 0) <= step]
                if previous:
                    _warn(warnings, f"Explicit resume at step {int(step)}; discarded later points from the previous session.")
            elif previous:
                retained = []
                _warn(warnings, "Independent or unverified training-session restart; showing only the latest trajectory.")
            active_session = session
            last_step = step if event == "train_begin" else None
            anonymous_index += 1
            sessions.append({"session_id": session or f"anonymous-{anonymous_index}",
                             "start_step": step, "explicit_begin": event == "train_begin"})
        if event != "log":
            continue
        if step is None:
            _warn(warnings, "Skipped a training log without a finite global step.")
            continue
        if last_step is not None and step < last_step:
            retained = []
            _warn(warnings, "Global step decreased without a verified resume; showing only the latest trajectory segment.")
        last_step = step
        retained.append(row)
    return retained, sessions


def read_training(run_dir: str | Path | None) -> dict[str, Any]:
    """Read one exact experiment directory, never a related/different run.

    Preference: training_log.jsonl, log_history.json, trainer_state.json. Empty
    or running logs do not silently fall back to possibly stale history files.
    """
    warnings: list[str] = []
    result: dict[str, Any] = {
        "source": None, "records": [], "warnings": warnings, "run_config": {},
        "metric_mapping": dict(METRIC_MAPPING), "metric_notes": dict(METRIC_NOTES),
        "available_metrics": [], "sessions": [],
    }
    if run_dir is None:
        warnings.append("Training directory unavailable; no training dynamics inferred.")
        return result
    directory = Path(run_dir).expanduser()
    config_path = directory / "run_config.json"
    if config_path.is_file():
        config = _read_json(config_path)
        if not isinstance(config, dict):
            raise ValueError(f"Training run_config must be an object: {config_path}")
        result["run_config"] = config
    rows = []
    for name in ("training_log.jsonl", "log_history.json", "trainer_state.json"):
        path = directory / name
        if not path.is_file():
            continue
        result["source"] = path
        if name.endswith(".jsonl"):
            rows = _jsonl(path, warnings)
        else:
            payload = _read_json(path)
            if name == "trainer_state.json":
                if not isinstance(payload, dict):
                    raise ValueError(f"Trainer state must be an object: {path}")
                payload = payload.get("log_history", [])
            if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
                raise ValueError(f"Training history must be a list of objects: {path}")
            rows = payload
        break
    if result["source"] is None:
        warnings.append(f"No persisted training log in {directory}; no training dynamics inferred.")
        return result
    selected, result["sessions"] = _select_trajectory(rows, warnings)
    clean_rows = []
    for row in selected:
        clean = {}
        for key, value in row.items():
            if key in _METADATA:
                clean[key] = value
                continue
            number = _number(value)
            if number is None:
                if value is not None:
                    _warn(warnings, f"Excluded nonnumeric/nonfinite training field: {key}.")
                continue
            clean[key] = int(number) if key == "step" else number
        clean_rows.append(clean)
    result["records"] = clean_rows
    result["available_metrics"] = sorted({key for row in clean_rows for key in row
                                          if key not in _METADATA | {"step", "epoch"}})
    if not clean_rows:
        warnings.append("Selected training source has no usable log events.")
    return result


def series(data: dict[str, Any], metric: str, split: str = "train",
           x: str = "epoch") -> list[tuple[float, float]]:
    """Return unsmoothed points; last metric at each global step wins.

    Literal source keys or METRIC_MAPPING aliases are accepted. Explicit eval_
    keys require split='eval'. Missing epochs are omitted, never estimated.
    """
    if split not in {"train", "eval"}:
        raise ValueError("split must be 'train' or 'eval'")
    if x not in {"epoch", "step"}:
        raise ValueError("x must be 'epoch' or 'step'")
    metric = METRIC_MAPPING.get(metric, metric)
    if metric.startswith("eval_"):
        if split != "eval":
            raise ValueError("An eval_ metric cannot be requested as a training series")
        base_metric = metric[5:]
    else:
        base_metric = metric
    key = f"eval_{base_metric}" if split == "eval" else base_metric
    warnings = data.setdefault("warnings", [])
    by_step = {}
    for row in data.get("records", []):
        if key not in row:
            continue
        step, x_value, y_value = (_number(row.get(k)) for k in ("step", x, key))
        if step is None or x_value is None or y_value is None:
            _warn(warnings, f"Omitted {key} point without finite {x} and value.")
            continue
        if base_metric in _SUPPORT_DIAGNOSTICS:
            count_key = "eval_support/num_prefixes" if split == "eval" else "support/num_prefixes"
            count = _number(row.get(count_key))
            config_source = data.get("run_config", {}).get("support_source")
            if count == 0 or (count is None and split == "train" and config_source == "none"):
                _warn(warnings, f"Excluded inactive zero-prefix placeholder values for {key}.")
                continue
        by_step[step] = (x_value, y_value)
    points = [by_step[step] for step in sorted(by_step)]
    # Sorting by epoch would silently join the wrong path across bad state.
    if any(points[i][0] < points[i - 1][0] for i in range(1, len(points))):
        _warn(warnings, f"Nonmonotonic {x} in {key}; use separate sessions or a step axis.")
        if x == "epoch":
            return []
    return points


__all__ = ["METRIC_MAPPING", "METRIC_NOTES", "read_training", "series"]
