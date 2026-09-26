from dehallucination_sdpo.collator import CompletionOnlyCollator, PreferenceCollator
from dehallucination_sdpo.collator_v2 import V2PreferenceCollator


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 99
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return {"input_ids": [ord(char) % 50 + 1 for char in text]}


def test_collator_masks_prompt_appends_eos_and_left_pads_generation_prompts():
    collator = PreferenceCollator(
        TinyTokenizer(), max_length=32, max_prompt_length=20, max_response_length=8
    )
    batch = collator([
        {"id": "a", "prompt": "long prompt ", "chosen": "yes", "rejected1": "no"},
        {"id": "b", "prompt": "p ", "chosen": "x", "rejected1": "z"},
    ])
    assert batch["prompt_input_ids"][1, 0].item() == 0
    assert batch["prompt_attention_mask"][1, 0].item() == 0
    chosen_labels = batch["chosen_labels"]
    assert (chosen_labels[0] == -100).any()
    non_masked = chosen_labels[0][chosen_labels[0] != -100]
    assert non_masked[-1].item() == 99


def test_sft_and_preference_chosen_sequences_are_identical():
    tokenizer = TinyTokenizer()
    preference = PreferenceCollator(
        tokenizer, max_length=32, max_prompt_length=20, max_response_length=8
    )([{"id": "x", "prompt": "prompt ", "chosen": "A", "rejected1": "B"}])
    sft = CompletionOnlyCollator(
        tokenizer, max_length=32, max_prompt_length=20, max_response_length=8
    )([{"id": "x", "prompt": "prompt ", "chosen": "A"}])
    assert preference["chosen_input_ids"].tolist() == sft["input_ids"].tolist()
    assert preference["chosen_labels"].tolist() == sft["labels"].tolist()


def test_v2_collator_preserves_mixed_full_slate_masks_and_padding_contract():
    def feature(example_id, actual_size):
        row = {
            "id": example_id,
            "prompt": "prompt ",
            "chosen": "chosen",
            "actual_slate_size": actual_size,
            "response_mask": [True] * actual_size + [False] * (20 - actual_size),
        }
        for index in range(1, 20):
            row[f"rejected{index}"] = (
                f"negative-{index}" if index < actual_size else "chosen"
            )
        return row

    collator = V2PreferenceCollator(
        TinyTokenizer(),
        max_length=64,
        max_prompt_length=32,
        max_response_length=24,
        max_slate_size=20,
        preference_neg_num=3,
    )
    batch = collator([feature("nineteen", 19), feature("twenty", 20)])
    assert batch["response_mask"].shape == (2, 20)
    assert batch["response_mask"].sum(1).tolist() == [19, 20]
    assert batch["actual_slate_size"].tolist() == [19, 20]
    padded_labels = batch["rejected19_labels"][0]
    chosen_labels = batch["chosen_labels"][0]
    assert padded_labels[padded_labels != -100].tolist() == chosen_labels[
        chosen_labels != -100
    ].tolist()
