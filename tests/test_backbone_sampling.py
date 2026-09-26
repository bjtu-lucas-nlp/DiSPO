"""Backbone-independent sampling compatibility; no model weights are loaded."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import ast
import math
import os
import shlex
import subprocess
import sys
from unittest.mock import patch

import torch

from dehallucination_sdpo.trainer import DehallucinationSDPOTrainer
from dehallucination_sdpo.trie import CatalogTrie


def _bare_trainer(top_k=None, *, do_sample=True, pad=0, eos=9):
    trainer = object.__new__(DehallucinationSDPOTrainer)
    trainer.catalog_tokenizer = SimpleNamespace(pad_token_id=pad, eos_token_id=eos)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda model: model)
    trainer.state = SimpleNamespace(global_step=0)
    trainer.args = SimpleNamespace(process_index=0)
    trainer.sample_max_new_tokens = 8
    trainer.sample_temperature = 1.0
    trainer.sample_top_p = 0.9
    trainer.sample_top_k = top_k
    trainer.sample_do_sample = do_sample
    trainer.support_seed = 1958
    trainer.trie = CatalogTrie()
    trainer.trie.insert([1, 2])
    return trainer


class _RecordingModel:
    def __init__(self):
        self.training = True
        self.config = SimpleNamespace(use_cache=False)
        self.generation_config = SimpleNamespace(top_k=20)
        self.kwargs = None
        self.effective_top_k = None

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def generate(self, **kwargs):
        self.kwargs = kwargs
        self.effective_top_k = kwargs.get("top_k", self.generation_config.top_k)
        return torch.cat((kwargs["input_ids"], torch.tensor([[0, 1, 2, 9, 0]])), dim=1)


def test_training_trim_preserves_sampled_pad_and_stops_at_first_eos():
    trainer = _bare_trainer()
    assert trainer._trim_generation([1, 0, 2, 0]) == [1, 0, 2, 0]
    assert trainer._trim_generation([1, 0, 2, 9, 0]) == [1, 0, 2, 9]
    assert trainer._trim_generation([9, 0, 0]) == [9]
    assert trainer._trim_generation([]) == []
    shared_pad_eos = _bare_trainer(pad=9)
    assert shared_pad_eos._trim_generation([1, 2, 9, 9]) == [1, 2, 9]
    no_eos = _bare_trainer(eos=None)
    assert no_eos._trim_generation([0, 1, 0]) == [0, 1, 0]


def test_on_policy_top_k_is_opt_in_and_sampled_pad_remains_a_trie_exit():
    batch = {
        "id": ["example"],
        "prompt_input_ids": torch.tensor([[4, 5]]),
        "prompt_attention_mask": torch.tensor([[1, 1]]),
    }
    for top_k, do_sample in ((None, True), (0, True), (7, True), (0, False)):
        trainer = _bare_trainer(top_k, do_sample=do_sample)
        model = _RecordingModel()
        continuations, diagnostics = trainer._sample(model, batch)
        assert continuations == [[0, 1, 2, 9]]
        assert diagnostics["on_policy/ooc_rate"] == 1.0
        assert diagnostics["on_policy/mean_exit_position"] == 0.0
        assert diagnostics["on_policy/complete_rate"] == 0.0
        if top_k is None or not do_sample:
            assert "top_k" not in model.kwargs
            assert model.effective_top_k == 20
        else:
            assert model.kwargs["top_k"] == top_k
            assert model.effective_top_k == top_k
        assert model.training is True
        assert model.config.use_cache is False


def test_trainer_rejects_invalid_sample_top_k_before_initialization():
    for invalid in (-1, 0.5, True, "0"):
        trainer = object.__new__(DehallucinationSDPOTrainer)
        try:
            trainer.__init__(
                model=None, ref_model=object(), tokenizer=None, trie=None,
                args=None, data_collator=None, sample_top_k=invalid,
            )
        except ValueError as error:
            assert "sample_top_k" in str(error)
        else:
            raise AssertionError(f"Invalid sample_top_k accepted: {invalid!r}")


def test_training_parsers_default_to_inherit_and_record_explicit_sample_top_k():
    # Execute the real CLI functions without importing optional training-only
    # dependencies such as datasets. Validation rejects bad top-k values before
    # touching artifacts, adapters, or model weights.
    project = Path(__file__).resolve().parent.parent
    modules = []
    for filename in ("train.py", "train_v2.py"):
        path = project / "scripts" / filename
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [
            node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in {"parse_args", "validate_args", "_require_nonempty"}
        ]
        module = ast.Module(
            body=[ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0,
            ), *functions], type_ignores=[],
        )
        namespace = {"argparse": argparse, "math": math}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        modules.append(SimpleNamespace(**namespace))
    required = [
        "train", "--model_name", "/base", "--sft_adapter", "/sft",
        "--artifact_dir", "/artifact", "--output_dir", "/output",
        "--run_name", "sampling-compatibility-test",
    ]
    for module in modules:
        with patch.object(sys, "argv", required):
            assert vars(module.parse_args())["sample_top_k"] is None
        with patch.object(sys, "argv", required + ["--sample_top_k", "0"]):
            args = module.parse_args()
            assert vars(args)["sample_top_k"] == 0
        for invalid in (-1, 1.5, True, "0"):
            args.sample_top_k = invalid
            try:
                module.validate_args(args)
            except ValueError as error:
                assert "sample_top_k" in str(error)
            else:
                raise AssertionError(f"Invalid CLI sample_top_k accepted: {invalid!r}")


def test_v2_wrapper_only_forwards_sample_top_k_when_explicit():
    project = Path(__file__).resolve().parent.parent
    environment = {**os.environ, "PYTHON_BIN": "/bin/echo"}
    environment.pop("SAMPLE_TOP_K", None)
    for top_k in (None, "0", "7"):
        current = dict(environment)
        if top_k is not None:
            current["SAMPLE_TOP_K"] = top_k
        completed = subprocess.run(
            ["bash", str(project / "commands/20_train_v2.sh"),
             "sdpo_v2_compute_matched", "1958"],
            cwd=project, env=current, check=True, capture_output=True, text=True,
        )
        arguments = shlex.split(completed.stdout)
        if top_k is None:
            assert "--sample_top_k" not in arguments
        else:
            assert arguments.count("--sample_top_k") == 1
            assert arguments[arguments.index("--sample_top_k") + 1] == top_k


if __name__ == "__main__":
    tests = [value for name, value in globals().copy().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"Passed {len(tests)} backbone sampling compatibility tests.")
