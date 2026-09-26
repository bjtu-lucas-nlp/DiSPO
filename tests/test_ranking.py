from types import SimpleNamespace

import torch

from dehallucination_sdpo.evaluation import ranking_metrics_from_rank
from dehallucination_sdpo.scoring import sequence_logps_from_batch, stable_rank


class FixedLogitModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.fixed_logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, input_ids, attention_mask, use_cache=False):
        del input_ids, attention_mask, use_cache
        batch = self.fixed_logits.shape[0]
        return SimpleNamespace(logits=self.fixed_logits[:batch] + self.anchor * 0)


def test_sequence_scorer_masks_prompt_and_padding_but_includes_eos():
    # Shifted labels are [-100, 2, 3, -100], so logits at positions 1 and 2
    # are scored. Token 3 is the synthetic EOS in this test.
    logits = torch.zeros((1, 5, 5), dtype=torch.float32)
    logits[0, 0, 4] = 100.0  # prompt-only position: must not affect score
    logits[0, 1, 2] = 2.0
    logits[0, 2, 3] = 3.0  # EOS prediction: must affect score
    logits[0, 3, 1] = 100.0  # padding-only position: must not affect score
    model = FixedLogitModel(logits)
    batch = {
        "input_ids": torch.tensor([[1, 1, 2, 3, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
        "labels": torch.tensor([[-100, -100, 2, 3, -100]]),
    }
    sums, counts = sequence_logps_from_batch(model, batch)
    expected = (
        torch.log_softmax(logits[0, 1], dim=-1)[2]
        + torch.log_softmax(logits[0, 2], dim=-1)[3]
    )
    assert counts.tolist() == [2]
    assert torch.allclose(sums[0], expected)
    assert not torch.allclose(sums[0], expected / 2)  # no length normalization


def test_ranking_metrics_match_hand_computation():
    ks = [1, 3, 5, 10]
    rank4 = ranking_metrics_from_rank(4, ks)
    assert rank4["overall_accuracy"] == 0.0
    assert rank4["hr_at_1"] == 0.0
    assert rank4["hr_at_3"] == 0.0
    assert rank4["hr_at_5"] == 1.0
    assert rank4["hr_at_10"] == 1.0
    assert abs(rank4["ndcg_at_5"] - 1.0 / torch.log2(torch.tensor(5.0)).item()) < 1e-7
    assert rank4["mrr"] == 0.25
    rank1 = ranking_metrics_from_rank(1, ks)
    assert rank1["overall_accuracy"] == rank1["hr_at_1"] == rank1["ndcg_at_1"] == 1.0


def test_stable_rank_uses_original_slate_index_for_exact_ties():
    rank, order, tie_size = stable_rank([-2.0, -1.0, -1.0], chosen_index=2)
    assert order == [1, 2, 0]
    assert rank == 2
    assert tie_size == 2


def test_candidate_scorer_matches_trainer_preference_forward():
    from dehallucination_sdpo.collator import CompletionOnlyCollator, PreferenceCollator
    from dehallucination_sdpo.trainer import DehallucinationSDPOTrainer

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 11
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, add_special_tokens=False):
            del add_special_tokens
            return {"input_ids": [ord(char) % 9 + 1 for char in text]}

    class DeterministicLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

        def forward(self, input_ids, attention_mask, use_cache=False):
            del attention_mask, use_cache
            vocab = 12
            base = torch.arange(vocab, dtype=torch.float32)[None, None, :]
            logits = -(
                base
                - ((input_ids[:, :, None] + 3) % vocab).float()
            ).abs()
            return SimpleNamespace(logits=logits + self.anchor * 0)

    tokenizer = Tokenizer()
    features = [
        {"id": "a", "prompt": "prompt ", "chosen": "Alpha", "rejected1": "Beta"},
        {"id": "b", "prompt": "p ", "chosen": "C", "rejected1": "Delta"},
    ]
    preference_batch = PreferenceCollator(
        tokenizer, max_length=32, max_prompt_length=20, max_response_length=10
    )(features)
    completion_batch = CompletionOnlyCollator(
        tokenizer, max_length=32, max_prompt_length=20, max_response_length=10
    )([
        {"id": row["id"], "prompt": row["prompt"], "chosen": row["chosen"]}
        for row in features
    ])
    trainer = object.__new__(DehallucinationSDPOTrainer)
    trainer.padding_value = tokenizer.pad_token_id
    trainer.label_pad_token_id = -100
    trainer.preference_micro_batch_size = 4
    model = DeterministicLM()
    trainer_scores = trainer._preference_forward(model, preference_batch)["chosen_logps"]
    evaluator_scores, evaluator_counts = sequence_logps_from_batch(model, completion_batch)
    assert evaluator_counts.tolist() == preference_batch["chosen_labels"].ne(-100).sum(1).tolist()
    assert torch.allclose(evaluator_scores, trainer_scores)


def test_ranking_validation_requires_eos_and_rejects_token_collisions():
    import importlib.util
    import sys
    import types

    if "peft" not in sys.modules and importlib.util.find_spec("peft") is None:
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *args, **kwargs: None
        peft_stub.prepare_model_for_kbit_training = lambda model, **kwargs: model
        sys.modules["peft"] = peft_stub

    from scripts.evaluate_ranking import (
        validate_frozen_ranking_rows,
        validate_rows,
    )

    class Tokenizer:
        eos_token_id = 9

        def __call__(self, text, add_special_tokens=False):
            del add_special_tokens
            # A and B deliberately collide; every other one-token title is unique.
            return {"input_ids": [1 if text in {"A", "B"} else ord(text[0]) + 10]}

    rows = [{
        "id": "x",
        "prompt": "prompt ",
        "chosen": "A",
        "candidates": list("ABCDEFGHIJ"),
    }]
    try:
        validate_rows(rows, Tokenizer(), [1, 3, 5, 10], 32, 32, False)
    except ValueError as error:
        assert "same scored token" in str(error)
    else:
        raise AssertionError("Candidate token collision was accepted")

    tokenizer = Tokenizer()
    tokenizer.eos_token_id = None
    try:
        validate_rows(rows, tokenizer, [1, 3, 5, 10], 32, 32, False)
    except ValueError as error:
        assert "eos_token_id" in str(error)
    else:
        raise AssertionError("EOS-free ranking was accepted")

    broken = rows + [{
        "id": "late-broken-row",
        "prompt": "prompt ",
        "chosen": "Z",
        "candidates": list("ABCDEFGHIJ"),
    }]
    try:
        validate_frozen_ranking_rows(broken, set("ABCDEFGHIJ"), [1, 3, 5, 10])
    except ValueError as error:
        assert "chosen must occur exactly once" in str(error)
    else:
        raise AssertionError("A broken chosen after a smoke-test slice was accepted")


def test_reward_reference_is_verified_by_manifest_content_not_path():
    import importlib.util
    import sys
    import types

    if "peft" not in sys.modules and importlib.util.find_spec("peft") is None:
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *args, **kwargs: None
        peft_stub.prepare_model_for_kbit_training = lambda model, **kwargs: model
        sys.modules["peft"] = peft_stub
    from scripts.evaluate_ranking import _validate_reward_provenance

    args = SimpleNamespace(reference_adapter_path="/same/path", beta=0.1)
    run_config = {"beta": 0.1, "sft_adapter": "/same/path"}
    policy_training = {"sft_initialization_adapter_sha256": "expected-hash"}
    try:
        _validate_reward_provenance(
            args,
            run_config,
            {"content_sha256": "overwritten-hash"},
            policy_training,
        )
    except ValueError as error:
        assert "manifest-bound SFT" in str(error)
    else:
        raise AssertionError("A same-path but overwritten SFT reference was accepted")
    verified = _validate_reward_provenance(
        args,
        {"beta": 0.1, "sft_adapter": "/old/unresolvable/path"},
        {"content_sha256": "expected-hash"},
        policy_training,
    )
    assert verified["training_reference_verified"] is True
    assert verified["recorded_reference_path_matches"] is False


def test_prompt_slate_scoring_never_mixes_or_splits_prompts():
    import importlib.util
    import sys
    import types

    if "peft" not in sys.modules and importlib.util.find_spec("peft") is None:
        peft_stub = types.ModuleType("peft")
        peft_stub.LoraConfig = object
        peft_stub.PeftModel = object
        peft_stub.get_peft_model = lambda *args, **kwargs: None
        peft_stub.prepare_model_for_kbit_training = lambda model, **kwargs: model
        sys.modules["peft"] = peft_stub
    from scripts.evaluate_ranking import score_all_candidates

    class RecordingCollator:
        def __init__(self):
            self.calls = []

        def __call__(self, features):
            self.calls.append([feature["id"] for feature in features])
            size = len(features)
            return {
                "input_ids": torch.ones(size, 2, dtype=torch.long),
                "attention_mask": torch.ones(size, 2, dtype=torch.long),
                "labels": torch.tensor([[-100, 1]] * size),
            }

    class UniformModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

        def forward(self, input_ids, attention_mask, use_cache=False):
            del attention_mask, use_cache
            return SimpleNamespace(
                logits=torch.zeros(
                    input_ids.shape[0], input_ids.shape[1], 3,
                    device=input_ids.device,
                ) + self.anchor * 0
            )

    rows = [
        {
            "id": "a",
            "prompt": "pa",
            "chosen": "a0",
            "candidates": ["a0", "a1"],
        },
        {
            "id": "b",
            "prompt": "pb",
            "chosen": "b0",
            "candidates": ["b0", "b1", "b2"],
        },
    ]
    collator = RecordingCollator()
    scores, counts = score_all_candidates(
        UniformModel(), rows, collator, 3, "toy", "prompt_slate"
    )
    assert [len(row) for row in scores] == [2, 3]
    assert counts == [[1, 1], [1, 1, 1]]
    assert collator.calls == [
        ["a::0", "a::1", "a::masked-padding-0"],
        ["b::0", "b::1", "b::2"],
    ]
    try:
        score_all_candidates(
            UniformModel(), rows, RecordingCollator(), 1, "toy", "prompt_slate"
        )
    except ValueError as error:
        assert "score_batch_size" in str(error)
    else:
        raise AssertionError("A split prompt slate was accepted")
