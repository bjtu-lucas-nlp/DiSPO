import json
from pathlib import Path
from types import SimpleNamespace

import torch

from dehallucination_sdpo.trainer_v2 import DehallucinationSDPOV2Trainer


class FakeAccelerator:
    device = torch.device("cpu")
    is_main_process = False
    num_processes = 1
    optimizer_step_was_skipped = False

    @staticmethod
    def reduce(value, reduction):
        assert reduction == "sum"
        return value


class PrefixLocalFakeModel:
    def __call__(self, input_ids, attention_mask):
        del attention_mask
        vocabulary = torch.arange(13, dtype=torch.float32)[None, None, :]
        centers = ((input_ids + 1) % 13).float()[:, :, None]
        return SimpleNamespace(logits=-(vocabulary - centers).abs())


def _bare_dual_trainer():
    trainer = object.__new__(DehallucinationSDPOV2Trainer)
    trainer.slate_mass_mode = "dual"
    trainer.slate_mass_budget = 0.1
    trainer.slate_mass_dual_lr = 0.5
    trainer.slate_mass_dual_max = 10.0
    trainer._dual_value = 0.0
    trainer._dual_updates = 0
    trainer._dual_at_cap_updates = 0
    trainer._dual_skipped_primal_steps = 0
    trainer._dual_pending_sum = 0.0
    trainer._dual_pending_count = 0.0
    trainer._dual_last_global_mass_loss = 0.0
    trainer._dual_last_violation = 0.0
    trainer._v2_last_finished_step = 0
    trainer._v2_loaded_checkpoint_step = None
    trainer.accelerator = FakeAccelerator()
    trainer.state = SimpleNamespace(global_step=0)
    return trainer


def test_v2_dual_accumulates_microbatches_and_updates_once_per_primal_step():
    trainer = _bare_dual_trainer()
    trainer._accumulate_dual_mass(torch.tensor([0.2, 0.4]))
    trainer._accumulate_dual_mass(torch.tensor([0.3]))
    assert trainer._dual_updates == 0
    trainer._finish_primal_step(1)
    assert trainer._dual_updates == 1
    assert abs(trainer._dual_last_global_mass_loss - 0.3) < 1e-7
    assert abs(trainer._dual_value - 0.1) < 1e-7
    assert trainer._dual_pending_count == 0
    try:
        trainer._finish_primal_step(1)
    except RuntimeError as error:
        assert "repeated" in str(error)
    else:
        raise AssertionError("Dual was updated twice for one optimizer step")


def test_v2_skipped_primal_step_discards_dual_observations():
    trainer = _bare_dual_trainer()
    trainer._accumulate_dual_mass(torch.tensor([0.7]))
    trainer.accelerator.optimizer_step_was_skipped = True
    trainer._finish_primal_step(1)
    assert trainer._dual_updates == 0
    assert trainer._dual_value == 0.0
    assert trainer._dual_pending_count == 0
    assert trainer._dual_skipped_primal_steps == 1


def test_v2_response_key_partition_keeps_k3_and_rank19_separate():
    trainer = object.__new__(DehallucinationSDPOV2Trainer)
    trainer.rank_neg_num = 19
    batch = {"chosen_input_ids": torch.ones(1, 1, dtype=torch.long)}
    for index in range(19, 0, -1):
        batch[f"rejected{index}_input_ids"] = torch.ones(1, 1, dtype=torch.long)
    preference = trainer._response_keys(batch, 3)
    ranking = trainer._response_keys(batch, 19)
    assert preference == ["chosen", "rejected1", "rejected2", "rejected3"]
    assert ranking[0] == "chosen"
    assert ranking[-1] == "rejected19"
    assert len(ranking) == 20


def test_v2_sequence_forward_is_example_major_and_preserves_response_mapping():
    trainer = object.__new__(DehallucinationSDPOV2Trainer)
    trainer.padding_value = 0
    trainer.label_pad_token_id = -100
    trainer.preference_micro_batch_size = 20
    batch = {}
    branches = {
        "chosen": (
            torch.tensor([[2, 3, 4, 5], [4, 5, 6, 7]]),
            torch.tensor([[-100, -100, 4, 5], [-100, -100, 6, 7]]),
        ),
        "rejected1": (
            torch.tensor([[2, 3, 8], [4, 5, 9]]),
            torch.tensor([[-100, -100, 8], [-100, -100, 9]]),
        ),
        "rejected2": (
            torch.tensor([[2, 3, 10, 11, 12], [4, 5, 1, 2, 3]]),
            torch.tensor(
                [[-100, -100, 10, 11, 12], [-100, -100, 1, 2, 3]]
            ),
        ),
    }
    for key, (input_ids, labels) in branches.items():
        batch[f"{key}_input_ids"] = input_ids
        batch[f"{key}_attention_mask"] = torch.ones_like(input_ids)
        batch[f"{key}_labels"] = labels
    model = PrefixLocalFakeModel()
    keys = list(branches)
    joint = trainer._sequence_forward(model, batch, keys)
    for key in keys:
        isolated = trainer._sequence_forward(model, batch, [key])
        assert torch.allclose(joint[f"{key}_logps"], isolated[f"{key}_logps"])
        assert torch.equal(joint[f"{key}_counts"], isolated[f"{key}_counts"])


def test_v2_checkpoint_state_requires_matching_hf_global_step(tmp_path: Path):
    trainer = _bare_dual_trainer()
    trainer.state.global_step = 7
    trainer.is_world_process_zero = lambda: True
    trainer.save_v2_state(tmp_path)
    (tmp_path / "trainer_state.json").write_text(
        json.dumps({"global_step": 7}), encoding="utf-8"
    )
    restored = _bare_dual_trainer()
    restored.load_v2_state(tmp_path)
    assert restored._v2_loaded_checkpoint_step == 7
    (tmp_path / "trainer_state.json").write_text(
        json.dumps({"global_step": 8}), encoding="utf-8"
    )
    mismatched = _bare_dual_trainer()
    try:
        mismatched.load_v2_state(tmp_path)
    except ValueError as error:
        assert "step mismatch" in str(error)
    else:
        raise AssertionError("Mismatched dual/HF checkpoint state was accepted")
