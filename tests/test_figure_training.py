"""Synthetic schema fixtures only; values are not experimental results."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from paper_figures.training import read_training, series


class TrainingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)

    def log(self, rows, suffix=""):
        (self.run / "training_log.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows) + suffix, encoding="utf-8")

    def test_train_eval_separation_and_same_step_dedup(self):
        self.log([
            {"event": "train_begin", "session_id": "a", "step": 0},
            {"event": "log", "session_id": "a", "step": 1, "epoch": .1, "loss": 2., "rewards/min_margin": .2},
            {"event": "log", "session_id": "a", "step": 1, "epoch": .1, "eval_loss": 3., "eval_rewards/min_margin": .3},
            {"event": "log", "session_id": "a", "step": 1, "epoch": .1, "loss": 1.5},
            {"event": "train_end", "session_id": "a", "step": 1, "loss": 999},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [(.1, 1.5)])
        self.assertEqual(series(data, "loss", split="eval"), [(.1, 3.)])
        self.assertEqual(series(data, "minimum_preference_margin"), [(.1, .2)])
        self.assertEqual(series(data, "eval_rewards/min_margin", split="eval"), [(.1, .3)])
        with self.assertRaises(ValueError):
            series(data, "eval_loss", split="train")

    def test_partial_tail_but_not_internal_corruption(self):
        self.log([{"step": 1, "epoch": .1, "loss": 2}], '{"step":2')
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [(.1, 2.)])
        self.assertTrue(any("truncated" in w for w in data["warnings"]))
        for text in ('{"step":2\n', '{bad}\n{"step":2}'):
            self.log([], text)
            with self.assertRaises(ValueError):
                read_training(self.run)

    def test_nonfinite_and_missing_epochs(self):
        self.log([
            {"step": 1, "epoch": .1, "loss": "nan"},
            {"step": 2, "epoch": .2, "loss": "inf"},
            {"step": 3, "loss": 4},
            {"step": 4, "epoch": .4, "loss": 3},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [(.4, 3.)])
        self.assertEqual(series(data, "loss", x="step"), [(3., 4.), (4., 3.)])

    def test_explicit_resume_removes_obsolete_later_points(self):
        self.log([
            {"event": "train_begin", "session_id": "a", "step": 0},
            {"event": "log", "session_id": "a", "step": 1, "epoch": .1, "loss": 3},
            {"event": "log", "session_id": "a", "step": 2, "epoch": .2, "loss": 2},
            {"event": "log", "session_id": "a", "step": 3, "epoch": .3, "loss": 1},
            {"event": "train_begin", "session_id": "b", "step": 1},
            {"event": "log", "session_id": "b", "step": 2, "epoch": .2, "loss": 5},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [(.1, 3.), (.2, 5.)])
        self.assertEqual(len(data["sessions"]), 2)

    def test_unverified_session_not_joined(self):
        self.log([
            {"event": "log", "session_id": "a", "step": 1, "epoch": .1, "loss": 9},
            {"event": "log", "session_id": "b", "step": 2, "epoch": .2, "loss": 3},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [(.2, 3.)])
        self.assertTrue(any("restart" in w for w in data["warnings"]))

    def test_zero_restart_replaces_history(self):
        self.log([
            {"event": "log", "session_id": "a", "step": 9, "epoch": .9, "loss": 9},
            {"event": "train_begin", "session_id": "b", "step": 0},
            {"event": "log", "session_id": "b", "step": 1, "epoch": .1, "loss": 3},
        ])
        self.assertEqual(series(read_training(self.run), "loss"), [(.1, 3.)])

    def test_history_fallback_and_decreasing_steps(self):
        (self.run / "log_history.json").write_text(json.dumps([
            {"step": 2, "epoch": .2, "loss": 7},
            {"step": 1, "epoch": .1, "loss": 3},
        ]), encoding="utf-8")
        data = read_training(self.run)
        self.assertEqual(data["source"].name, "log_history.json")
        self.assertEqual(series(data, "loss"), [(.1, 3.)])

    def test_state_fallback(self):
        (self.run / "trainer_state.json").write_text(json.dumps({
            "log_history": [{"step": 1, "epoch": .1, "eval_loss": 2}]
        }), encoding="utf-8")
        data = read_training(self.run)
        self.assertEqual(data["source"].name, "trainer_state.json")
        self.assertEqual(series(data, "loss", split="eval"), [(.1, 2.)])

    def test_inactive_support_not_measured_perfection(self):
        self.log([
            {"step": 1, "epoch": .1, "support/hazard": 0, "support/num_prefixes": 0},
            {"step": 2, "epoch": .2, "support/hazard": .05, "support/num_prefixes": 20},
            {"step": 2, "epoch": .2, "eval_support/hazard": .02, "eval_support/num_prefixes": 10},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "prefix_support_hazard"), [(.2, .05)])
        self.assertEqual(series(data, "prefix_support_hazard", split="eval"), [(.2, .02)])

    def test_absent_no_fabrication(self):
        data = read_training(self.run)
        self.assertIsNone(data["source"])
        self.assertEqual(series(data, "loss"), [])
        self.assertTrue(data["warnings"])
        self.assertEqual(read_training(None)["records"], [])

    def test_nonmonotonic_epochs_not_sorted(self):
        self.log([
            {"step": 1, "epoch": .5, "loss": 4},
            {"step": 2, "epoch": .2, "loss": 3},
        ])
        data = read_training(self.run)
        self.assertEqual(series(data, "loss"), [])
        self.assertEqual(series(data, "loss", x="step"), [(1., 4.), (2., 3.)])


if __name__ == "__main__":
    unittest.main()
