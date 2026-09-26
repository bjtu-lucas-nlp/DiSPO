"""Tiny metadata/byte fixtures only; no generated scientific evidence or GPU."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_drift_checkpoints.py"
SPEC = importlib.util.spec_from_file_location("evaluate_drift_checkpoints", MODULE)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class CheckpointPlannerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)
        self.project = self.root / "project"
        self.project.mkdir()
        self.run = self.root / "DPO"
        self.sft = self.root / "SFT" / "final_model"
        self.model = self.root / "base"
        self.model.mkdir()
        self.artifact = self.root / "artifact"
        for name in ("train.jsonl", "validation.jsonl", "catalog.json", "manifest.json"):
            write_json(self.artifact / name, {})
        self.make_adapter(self.sft)
        write_json(self.sft.parent / "run_config.json", {"seed": 1958})
        self.config = {"seed": 1958, "neg_num": 1, "beta": 0.1, "support_source": "none",
                       "model_name": str(self.model), "artifact_dir": str(self.artifact),
                       "sft_adapter": str(self.sft), "load_in_4bit": True,
                       "cutoff_len": 2048, "max_prompt_length": 1536, "max_response_length": 256}
        write_json(self.run / "run_config.json", self.config)
        for step in (10, 20, 40, 70, 100):
            path = self.run / f"checkpoint-{step}"
            self.make_adapter(path)
            write_json(path / "trainer_state.json", {"global_step": step, "epoch": step / 100 * 3,
                                                       "best_metric": -step})
        self.args = m.parse_args(["--run_dir", str(self.run), "--sft_adapter", str(self.sft),
                                  "--model_name", str(self.model), "--artifact_dir", str(self.artifact),
                                  "--output_dir", str(self.root / "curve")])

    def make_adapter(self, path):
        write_json(path / "adapter_config.json", {"peft_type": "LORA"})
        (path / "adapter_model.safetensors").write_bytes(b"unit-test-weight-placeholder")

    def plan(self):
        return m.build_plan(self.args, self.project)

    def complete_fixture(self, point, settings):
        directory = Path(point["eval_dir"])
        arguments = dict(settings)
        arguments.update(adapter_path=point["adapter_path"], output_dir=point["eval_dir"],
                         reference_adapter_path=settings["sft_adapter"] if point["step"] else "")
        write_json(directory / "inference_status.json", {"completed": True, "status": "completed",
                   "dry_run": False, "tasks": settings["tasks"], "arguments": arguments})
        for task in settings["tasks"]:
            suffix = "candidate_ranking" if task == "ranking" else task
            write_json(directory / f"validation_{suffix}" / "metrics.json", {
                "formal_evaluation_eligible": True, "policy_adapter_sha256": point["adapter_sha256"],
                "split_sha256": settings["artifact_file_sha256"]["validation.jsonl"],
                "catalog_sha256": settings["artifact_file_sha256"]["catalog.json"]})

    def test_uniform_true_steps_and_common_initialization(self):
        plan = self.plan()
        self.assertEqual([p["step"] for p in plan["points"]], [0, 10, 40, 70, 100])
        self.assertEqual(plan["method"], "DPO")
        self.assertEqual(plan["training_neg_num"], 1)
        self.assertIs(plan["subset"], False)
        self.assertFalse(self.args.execute)

    def test_fixed_protocol_and_reference_handling(self):
        plan = self.plan()
        command = plan["points"][1]["inference_command"]
        for option, value in (("--score_batching", "prompt_slate"), ("--score_batch_size", "20"),
                              ("--max_samples", "0"), ("--split", "validation"),
                              ("--reference_adapter_path", str(self.sft))):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertNotIn("--reference_adapter_path", plan["points"][0]["inference_command"])
        bind = plan["points"][0]["binding_command"]
        self.assertEqual(bind[bind.index("--run_config") + 1], str(self.sft.parent / "run_config.json"))
        self.assertNotIn("--overwrite", bind)

    def test_mismatching_own_step_rejected(self):
        write_json(self.run / "checkpoint-10" / "trainer_state.json", {"global_step": 999})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.plan()

    def test_v2_rejected(self):
        self.config["objective_schema_version"] = 2
        write_json(self.run / "run_config.json", self.config)
        with self.assertRaisesRegex(ValueError, "LEGACY"):
            self.plan()

    def test_dehall_rejected(self):
        self.config["lambda_support"] = 0.03
        write_json(self.run / "run_config.json", self.config)
        with self.assertRaisesRegex(ValueError, "plain legacy"):
            self.plan()

    def test_final_best_is_not_mislabeled_last(self):
        self.make_adapter(self.run / "final_adapter")
        write_json(self.run / "trainer_state.json", {"global_step": 1000, "best_model_checkpoint": "checkpoint-40"})
        plan = self.plan()
        self.assertEqual(plan["points"][-1]["step"], 100)
        self.assertTrue(all("final_adapter" not in p["adapter_path"] for p in plan["points"]))

    def test_manifest_hash_mismatch_rejected(self):
        write_json(self.sft / "policy_manifest.json", {"policy_manifest_schema_version": 3, "completed": True,
                                                       "adapter_content_sha256": "incorrect"})
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.plan()

    def test_existing_valid_manifest_not_overwritten(self):
        write_json(self.sft / "policy_manifest.json", {"policy_manifest_schema_version": 3, "completed": True,
                                                       "adapter_content_sha256": m.adapter_hash(self.sft)})
        self.assertIsNone(self.plan()["points"][0]["binding_command"])

    def test_seed_mismatch_rejected(self):
        self.args.seed = 1960
        with self.assertRaisesRegex(ValueError, "archived training seed"):
            self.plan()

    def test_dryrun_never_executes_or_creates_evaluation(self):
        plan = self.plan()
        with patch.object(m.subprocess, "run") as run:
            m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)
        run.assert_not_called()
        self.assertTrue((Path(self.args.output_dir) / "checkpoint_trajectory.json").is_file())
        self.assertFalse(Path(plan["points"][0]["eval_dir"]).exists())
        self.assertFalse((self.sft / "policy_manifest.json").exists())

    def test_partial_outputs_never_overwritten(self):
        plan = self.plan()
        m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)
        write_json(Path(plan["points"][0]["eval_dir"]) / "inference_status.json", {"completed": False})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            m.run_plan(self.plan(), Path(self.args.output_dir), True, "1", self.project)

    def test_reuse_only_verified_completed_same_settings(self):
        plan = self.plan()
        point = plan["points"][1]
        self.complete_fixture(point, plan["settings"])
        m.validate_completed(point, plan["settings"])
        status_file = Path(point["eval_dir"]) / "inference_status.json"
        status = m.read_json(status_file)
        status["arguments"]["score_batch_size"] = 4
        write_json(status_file, status)
        with self.assertRaisesRegex(ValueError, "score_batch_size mismatch"):
            m.validate_completed(point, plan["settings"])

    def test_changed_adapter_rejects_old_plan(self):
        plan = self.plan()
        m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)
        (self.run / "checkpoint-10" / "adapter_model.safetensors").write_bytes(b"new-weight-bytes")
        with self.assertRaisesRegex(ValueError, "content changed"):
            m.run_plan(self.plan(), Path(self.args.output_dir), False, "1", self.project)

    def test_changed_artifact_rejects_old_plan(self):
        plan = self.plan()
        m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)
        write_json(self.artifact / "validation.jsonl", {"changed": True})
        with self.assertRaisesRegex(ValueError, "settings changed"):
            m.run_plan(self.plan(), Path(self.args.output_dir), False, "1", self.project)

    def test_checkpoint_count_must_include_endpoints(self):
        self.args.max_checkpoints = 1
        with self.assertRaisesRegex(ValueError, ">=2"):
            self.plan()

    def test_bootstrap_count_is_configurable_and_protocol_bound(self):
        self.args.bootstrap_samples = 100
        plan = self.plan()
        self.assertEqual(plan["settings"]["bootstrap_samples"], 100)
        command = plan["points"][1]["inference_command"]
        self.assertEqual(command[command.index("--bootstrap_samples") + 1], "100")
        self.args.bootstrap_samples = 99
        with self.assertRaisesRegex(ValueError, ">=100"):
            self.plan()

    def test_legacy_namespace_defaults_remain_supported(self):
        del self.args.bootstrap_samples
        del self.args.sft_eval_dir
        self.assertEqual(self.plan()["settings"]["bootstrap_samples"], 10000)

    def test_training_metadata_uses_archived_values_without_assumed_defaults(self):
        self.assertIsNone(self.plan()["training_metadata"]["batch_size"])
        self.config.update(batch_size=2, gradient_accumulation_steps=3, num_train_epochs=1.5)
        write_json(self.run / "run_config.json", self.config)
        metadata = self.plan()["training_metadata"]
        self.assertEqual(metadata["batch_size"], 2)
        self.assertEqual(metadata["gradient_accumulation_steps"], 3)
        self.assertEqual(metadata["effective_batch_size_per_device"], 6)
        self.assertEqual(metadata["num_train_epochs"], 1.5)

    def make_shared_sft(self):
        manifest = {"policy_manifest_schema_version": 3, "completed": True,
                    "adapter_content_sha256": m.adapter_hash(self.sft),
                    "run_config_path": str(self.sft.parent / "run_config.json"),
                    "run_config_sha256": m.file_hash(self.sft.parent / "run_config.json")}
        write_json(self.sft / "policy_manifest.json", manifest)
        plan = self.plan()
        point = plan["points"][0]
        point["eval_dir"] = str(self.root / "shared_sft_evaluation")
        self.complete_fixture(point, plan["settings"])
        for task in plan["settings"]["tasks"]:
            suffix = "candidate_ranking" if task == "ranking" else task
            path = Path(point["eval_dir"]) / f"validation_{suffix}" / "metrics.json"
            metrics = m.read_json(path)
            metrics.update(policy_training_run_provenance={
                "checkpoint_binding_verified": True,
                "sha256": manifest["run_config_sha256"],
                "policy_manifest_sha256": m.file_hash(self.sft / "policy_manifest.json")},
                manifest_sha256=plan["settings"]["artifact_file_sha256"]["manifest.json"],
                split="validation", n_full_split_examples=1, n_evaluated_examples=1)
            write_json(path, metrics)
        self.args.sft_eval_dir = point["eval_dir"]
        return Path(point["eval_dir"])

    def test_shared_measured_sft_is_read_only_and_never_scheduled(self):
        directory = self.make_shared_sft()
        before = {str(path): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
        plan = self.plan()
        point = plan["points"][0]
        self.assertEqual(point["status"], "completed")
        self.assertTrue(point["external_reuse"])
        self.assertIsNone(point["binding_command"])
        self.assertIsNone(point["inference_command"])
        with patch.object(m.subprocess, "run") as run:
            m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)
        run.assert_not_called()
        self.assertEqual(before, {str(path): path.read_bytes() for path in directory.rglob("*") if path.is_file()})
        self.assertFalse((Path(self.args.output_dir) / "step_00000000").exists())

    def test_shared_sft_wrong_tasks_or_bootstrap_rejected(self):
        self.make_shared_sft()
        self.args.tasks.append("sample10")
        with self.assertRaisesRegex(ValueError, "task mismatch"):
            self.plan()
        self.args.tasks.remove("sample10")
        self.args.bootstrap_samples = 100
        with self.assertRaisesRegex(ValueError, "bootstrap_samples mismatch"):
            self.plan()

    def test_shared_sft_partial_or_missing_is_never_run(self):
        directory = self.make_shared_sft()
        write_json(directory / "inference_status.json", {"completed": False})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.plan()
        self.args.sft_eval_dir = str(self.root / "missing_sft")
        with self.assertRaises(FileNotFoundError):
            self.plan()

    def test_shared_sft_requires_verified_matching_provenance(self):
        directory = self.make_shared_sft()
        path = directory / "validation_greedy" / "metrics.json"
        metrics = m.read_json(path)
        metrics["policy_training_run_provenance"]["policy_manifest_sha256"] = "other"
        write_json(path, metrics)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.plan()

    def test_shared_sft_mutation_after_plan_rejected_without_execution(self):
        directory = self.make_shared_sft()
        plan = self.plan()
        path = directory / "validation_greedy" / "metrics.json"
        metrics = m.read_json(path)
        metrics["unrelated_new_field"] = "changed"
        write_json(path, metrics)
        with patch.object(m.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "metadata changed"):
                m.run_plan(plan, Path(self.args.output_dir), True, "1", self.project)
        run.assert_not_called()
        self.assertFalse(Path(self.args.output_dir).exists())

    def test_run_config_mutation_after_plan_rejected_without_execution(self):
        plan = self.plan()
        self.config["num_train_epochs"] = 9
        write_json(self.run / "run_config.json", self.config)
        with patch.object(m.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "run_config changed"):
                m.run_plan(plan, Path(self.args.output_dir), True, "1", self.project)
        run.assert_not_called()

    def test_checkpoint_state_mutation_after_plan_rejected(self):
        plan = self.plan()
        write_json(self.run / "checkpoint-10" / "trainer_state.json", {"global_step": 10, "epoch": 99})
        with self.assertRaisesRegex(ValueError, "trainer_state changed"):
            m.run_plan(plan, Path(self.args.output_dir), False, "1", self.project)

    def test_performance_values_never_choose_steps(self):
        before = [p["step"] for p in self.plan()["points"]]
        for step in (10, 20, 40, 70, 100):
            write_json(self.run / f"checkpoint-{step}" / "trainer_state.json", {
                "global_step": step, "epoch": step / 100 * 3, "best_metric": 100000 / step})
        self.assertEqual(before, [p["step"] for p in self.plan()["points"]])

    def test_archived_training_input_snapshot_must_match(self):
        self.config["training_input_snapshot"] = {
            "artifact_content_sha256": {key: m.file_hash(self.artifact / name)
                for key, name in (("train", "train.jsonl"), ("validation", "validation.jsonl"),
                                  ("catalog", "catalog.json"), ("manifest", "manifest.json"))},
            "input_adapters": {"sft_adapter": {"adapter_content_sha256": m.adapter_hash(self.sft)}}}
        write_json(self.run / "run_config.json", self.config)
        self.assertEqual(self.plan()["training_input_snapshot_status"], "recorded artifact/SFT content verified")
        write_json(self.artifact / "train.jsonl", {"changed_after_training": True})
        with self.assertRaisesRegex(ValueError, "process-start.*train"):
            self.plan()

    def test_checkpoint_alias_cannot_masquerade_as_later_saved_step(self):
        (self.run / "checkpoint-200").symlink_to(self.run / "checkpoint-100", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "aliases"):
            self.plan()


if __name__ == "__main__":
    unittest.main()
