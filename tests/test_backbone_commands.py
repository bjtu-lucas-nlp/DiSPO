"""CPU-only command-contract tests; never import torch or start a model."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "commands" / "30_backbone_experiments.sh"
DATASETS = ("movielens", "yelp", "amazon_book", "amazon_movie", "amazon_cd")
BACKBONES = ("qwen3_8b", "llama31_8b_instruct")
STAGES = ("preflight", "sft", "dpo", "sdpo", "calibrate", "dehall",
          "infer_sft", "infer_dpo", "infer_sdpo", "infer_dehall")


def actual_parser(path: Path) -> argparse.ArgumentParser:
    """Compile only actual parser construction; no project/dependency imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == ("parse_args" if any(
                        isinstance(item, ast.FunctionDef) and item.name == "parse_args"
                        for item in tree.body) else "main"))
    statements = []
    for node in function.body:
        if isinstance(node, ast.Return):
            break
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and (
            isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "parse_args"
        ):
            break
        statements.append(node)
    function = ast.FunctionDef(name="make_parser", args=ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[*statements, ast.Return(value=ast.Name(id="parser", ctx=ast.Load()))],
        decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {
        "argparse": argparse,
        "TASK_ORDER": ("ranking", "greedy", "sample10", "beam10", "sample100"),
        "TASK_ALIASES": {"main": (), "all": ()},
    }
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["make_parser"]()


class BackboneCommandsTests(unittest.TestCase):
    def validate_embedded(self, mode, root):
        code = SCRIPT.read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        arguments = ["validator", mode, str(root / "artifact"), str(root / "model"),
                     "qwen3", "movielens", "19", "1958", str(root / "sft"),
                     str(root / "calibration"), str(root / "calibration" /
                     "validation_candidate_ranking" / "slate_mass_calibration.json"), ""]
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", arguments), redirect_stdout(output), redirect_stderr(errors):
            exec(compile(code, str(SCRIPT), "exec"), {"__name__": "__main__"})
        return output.getvalue(), errors.getvalue()

    def launch(self, stage, backbone="qwen3_8b", dataset="movielens", seed="1958", **overrides):
        environment = dict(os.environ)
        for name in ("MODEL_NAME", "GPU", "BATCH_SIZE", "GRAD_ACCUM", "EVAL_BATCH_SIZE",
                     "EVAL_SPLIT", "WORLD_SIZE", "LOCAL_RANK"):
            environment.pop(name, None)
        environment.update({"DRY_RUN": "1", "PYTHON_BIN": sys.executable})
        environment.update(overrides)
        return subprocess.run(["bash", str(SCRIPT), backbone, dataset, stage, seed],
                              cwd=ROOT, env=environment, capture_output=True, text=True)

    def commands(self, result):
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return [shlex.split(line[len("COMMAND "):]) for line in result.stdout.splitlines()
                if line.startswith("COMMAND ")]

    def parsed(self, command):
        if "-m" in command:
            index = command.index("-m")
            path = ROOT / (command[index + 1].replace(".", "/") + ".py")
            arguments = command[index + 2:]
        else:
            index = command.index("inference.py")
            path, arguments = ROOT / "inference.py", command[index + 1:]
        return actual_parser(path).parse_args(arguments)

    def test_every_backbone_dataset_stage_matches_real_cli_without_gpu(self):
        for backbone in BACKBONES:
            for dataset in DATASETS:
                for stage in STAGES:
                    with self.subTest(backbone=backbone, dataset=dataset, stage=stage):
                        commands = self.commands(self.launch(stage, backbone, dataset))
                        self.assertEqual(len(commands), 2 if stage == "calibrate" else 1)
                        for command in commands:
                            self.parsed(command)
                            self.assertNotIn("Mistral", " ".join(command))
                            self.assertNotIn("mistral", " ".join(command))

    def test_no_stale_paths_or_objective_environment_leaks(self):
        overrides = {key: "/stale/mistral" for key in (
            "ARTIFACT_DIR", "SFT_ADAPTER", "RUN_ROOT", "SDPO_RUN_ROOT", "DEHALL_RUN_ROOT",
            "MASS_CALIBRATION_JSON", "MASS_BUDGET", "SUPPORT_CATALOG_PATH", "SUPPORT_CATALOG_SCOPE",
            "TRAINER_RESUME", "LOG_ROOT", "LAMBDA_RANK", "SFT_EPOCHS", "DPO_EPOCHS")}
        command, = self.commands(self.launch("dehall", **overrides))
        args = self.parsed(command)
        self.assertNotIn("/stale", " ".join(command))
        self.assertEqual(args.lambda_rank, 0.03)
        self.assertEqual(args.num_train_epochs, 3)
        self.assertEqual(args.support_catalog_path, "")
        self.assertEqual(args.support_catalog_scope, "")
        self.assertEqual(args.sample_top_k, 0)
        self.assertEqual(args.preference_micro_batch_size, 20)
        self.assertEqual(args.preference_neg_num, 3)
        self.assertEqual(args.rank_neg_num, 19)
        self.assertEqual(args.slate_mass_mode, "dual")
        self.assertEqual(args.slate_mass_budget_rule, "preserve_sft_validation_mean")
        self.assertEqual(args.lambda_support, 0.03)

    def test_legacy_entrypoints_objectives_and_output_names(self):
        for stage, k, subdir in (("dpo", 1, "dpo_k1"), ("sdpo", 3, "sdpo_k3")):
            command, = self.commands(self.launch(stage))
            args = self.parsed(command)
            self.assertIn("scripts.train", command)
            self.assertEqual(args.neg_num, k)
            self.assertEqual(args.support_source, "none")
            self.assertEqual(args.lambda_support, 0)
            self.assertTrue(args.output_dir.endswith("/" + subdir))
            self.assertTrue(args.sft_adapter.endswith("/sft/final_model"))
        sft, = self.commands(self.launch("sft"))
        args = self.parsed(sft)
        self.assertEqual(args.num_train_epochs, 3)
        self.assertEqual(args.lora_dropout, 0.1)

    def test_batch16_and_microbatch_override(self):
        for stage in ("sft", "dpo", "sdpo", "dehall"):
            command, = self.commands(self.launch(stage))
            args = self.parsed(command)
            self.assertEqual((args.batch_size, args.gradient_accumulation_steps), (2, 8))
            if stage != "sft":
                self.assertEqual(args.eval_batch_size, 2)
            command, = self.commands(self.launch(
                stage, BATCH_SIZE="1", GRAD_ACCUM="16", EVAL_BATCH_SIZE="1"
            ))
            args = self.parsed(command)
            self.assertEqual((args.batch_size, args.gradient_accumulation_steps), (1, 16))
            if stage != "sft":
                self.assertEqual(args.eval_batch_size, 1)
        bad = self.launch("dehall", BATCH_SIZE="4", GRAD_ACCUM="16")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("batch64", bad.stderr)
        stale = self.launch("dehall", BATCH_SIZE="2", GRAD_ACCUM="4")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("batch8", stale.stderr)

    def test_inference_full_validation_and_explicit_test_isolation(self):
        for stage in ("infer_sft", "infer_dpo", "infer_sdpo", "infer_dehall"):
            command, = self.commands(self.launch(stage))
            args = self.parsed(command)
            self.assertEqual(args.tasks, ["all"])
            self.assertEqual(args.split, "validation")
            self.assertEqual(args.max_samples, 0)
            self.assertEqual(args.score_batching, "prompt_slate")
            self.assertEqual(args.score_batch_size, 20)
            self.assertEqual(args.top_k, 0)
            self.assertEqual(args.max_new_tokens, 256)
            self.assertEqual(bool(args.reference_adapter_path), stage != "infer_sft")
            test_command, = self.commands(self.launch(stage, EVAL_SPLIT="test"))
            test_args = self.parsed(test_command)
            self.assertEqual(test_args.split, "test")
            self.assertNotEqual(args.output_dir, test_args.output_dir)
        calibration = self.commands(self.launch("calibrate", EVAL_SPLIT="test"))
        self.assertEqual(self.parsed(calibration[0]).split, "validation")

    def test_space_and_quote_paths_are_shell_escaped(self):
        model = "/path with spaces/it's Qwen3-8B"
        command, = self.commands(self.launch("sft", MODEL_NAME=model))
        self.assertEqual(self.parsed(command).model_name, model)

    def test_dry_run_never_invokes_python_or_creates_outputs(self):
        before_logs = set((ROOT / "logs_backbones").rglob("*")) if (ROOT / "logs_backbones").exists() else set()
        for stage in STAGES:
            self.commands(self.launch(stage, seed="271828", PYTHON_BIN="/does/not/exist/python"))
        after_logs = set((ROOT / "logs_backbones").rglob("*")) if (ROOT / "logs_backbones").exists() else set()
        self.assertEqual(before_logs, after_logs)
        self.assertFalse((ROOT.parents[1] / "save_model" / "DeHall_LegacyNoise1" /
                          "BackbonesRawCompletionSFT3EpV1" / "qwen3_8b_movielens" / "seed271828").exists())

    def test_bad_inputs_fail_before_launch(self):
        for overrides in ({"GPU": "0,1"}, {"WORLD_SIZE": "2"}, {"LOCAL_RANK": "0"},
                          {"EVAL_SPLIT": "train"}, {"BATCH_SIZE": "0"}):
            self.assertNotEqual(self.launch("sft", **overrides).returncode, 0)
        for stage, backbone, dataset, seed in (("oops", "qwen3_8b", "movielens", "1958"),
                                              ("sft", "mistral", "movielens", "1958"),
                                              ("sft", "qwen3_8b", "oops", "1958"),
                                              ("sft", "qwen3_8b", "movielens", "../old")):
            self.assertNotEqual(self.launch(stage, backbone, dataset, seed).returncode, 0)

    def test_real_toy_artifact_preflight_and_version_warning(self):
        from dehallucination_sdpo.data import sha256_file
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact, model = root / "artifact", root / "model"
            artifact.mkdir()
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            hashes = {}
            for split in ("train", "validation", "test"):
                path = artifact / f"{split}.jsonl"
                path.write_text(json.dumps({"id": split, "prompt": "choose ", "chosen": "A", "candidates": ["A", "B"], "negative_pool": ["B"]}) + "\n")
                hashes[split] = sha256_file(path)
            catalog = artifact / "catalog.json"
            catalog.write_text(json.dumps({"titles": ["A", "B"]}))
            hashes["catalog"] = sha256_file(catalog)
            manifest = {"dataset": "movielens", "protocol": "legacy_noise_ratio_protocol",
                        "noise_ratio": 1, "test_protocol": "clean", "max_negatives": 19,
                        "seed": 1958, "catalog_scope": "observed_union", "artifact_sha256": hashes,
                        "split_counts": {"train": 1, "validation": 1, "test": 1}}
            (artifact / "manifest.json").write_text(json.dumps(manifest))
            with patch("importlib.metadata.version", return_value="4.57.0"):
                output, errors = self.validate_embedded("common", root)
                self.assertIn("Verified movielens", output)
                self.assertIn("WARNING", errors)
                self.assertIn("do not blindly downgrade", errors)
            with patch("importlib.metadata.version", return_value="4.50.0"):
                with self.assertRaisesRegex(ValueError, "requires transformers>=4.51"):
                    self.validate_embedded("common", root)
            (model / "config.json").write_text(json.dumps({"model_type": "mistral"}))
            with self.assertRaisesRegex(ValueError, "not the selected backbone"):
                self.validate_embedded("common", root)

    def test_completed_ranking_reuse_rejects_dry_partial_and_wrong_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calibration = root / "calibration"
            ranking = calibration / "validation_candidate_ranking"
            ranking.mkdir(parents=True)
            (ranking / "candidate_scores.jsonl").write_text("{}\n")
            (ranking / "metrics.json").write_text("{}\n")
            arguments = {"model_name": str(root / "model"), "adapter_path": str(root / "sft"),
                         "artifact_dir": str(root / "artifact"), "output_dir": str(calibration),
                         "split": "validation", "seed": 1958, "max_samples": 0,
                         "score_batching": "prompt_slate", "score_batch_size": 20,
                         "cutoff_len": 2048, "max_prompt_length": 1536,
                         "max_response_length": 256, "load_in_4bit": True, "beta": 0.1}
            status = {"completed": True, "status": "completed", "dry_run": False,
                      "tasks": ["ranking"], "steps": [{"name": "ranking", "status": "completed"}],
                      "arguments": arguments}
            status_path = calibration / "inference_status.json"
            status_path.write_text(json.dumps(status))
            self.assertIn("Verified completed", self.validate_embedded("ranking", root)[0])
            for key, value in (("completed", False), ("dry_run", True), ("status", "failed")):
                broken = {**status, key: value}
                status_path.write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, "incomplete/failed/dry-run"):
                    self.validate_embedded("ranking", root)
            status["arguments"]["adapter_path"] = str(root / "stale_mistral_sft")
            status_path.write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError, "adapter_path does not match"):
                self.validate_embedded("ranking", root)


if __name__ == "__main__":
    unittest.main()
