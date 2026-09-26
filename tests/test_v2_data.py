import json
import math
from pathlib import Path

from dehallucination_sdpo.data import preference_view, sha256_file
from dehallucination_sdpo.data_v2 import (
    load_effective_adapter_config,
    preference_rank_view,
    resolve_support_catalog,
    validate_mass_calibration,
    validate_tokenized_full_slates,
)
from scripts.calibrate_slate_mass import bind_ranking_source, summarize


class ToyTokenizer:
    eos_token_id = 99

    def __init__(self, collisions=None, long_title=None):
        self.collisions = set(collisions or [])
        self.long_title = long_title

    def _one(self, text):
        if text in self.collisions:
            return [7]
        if text == self.long_title:
            return list(range(20))
        return [1 + ord(character) % 80 for character in str(text)]

    def __call__(self, value, add_special_tokens=False):
        assert add_special_tokens is False
        if isinstance(value, list):
            return {"input_ids": [self._one(item) for item in value]}
        return {"input_ids": self._one(value)}


def _row():
    candidates = [f"item-{index:02d}" for index in range(20)]
    return {
        "id": "train-00000000",
        "prompt": "Choose one: ",
        "chosen": candidates[7],
        "candidates": candidates,
        "negative_pool": [item for item in candidates if item != candidates[7]],
    }


def test_v2_data_keeps_legacy_k3_order_but_exposes_all_19():
    row = _row()
    legacy = preference_view([row], 3)[0]
    v2 = preference_rank_view(
        [row], preference_neg_num=3, rank_neg_num=19, slate_size=20
    )[0]
    assert [v2[f"rejected{i}"] for i in range(1, 4)] == [
        legacy[f"rejected{i}"] for i in range(1, 4)
    ]
    assert len([key for key in v2 if key.startswith("rejected")]) == 19
    assert set(v2[f"rejected{i}"] for i in range(1, 20)) == (
        set(row["candidates"]) - {row["chosen"]}
    )


def test_v2_data_rejects_invalid_candidates_or_frozen_preference_pool():
    base = _row()
    invalid_rows = []
    duplicate = dict(base)
    duplicate["candidates"] = list(base["candidates"])
    duplicate["candidates"][-1] = duplicate["candidates"][0]
    invalid_rows.append(duplicate)
    chosen_leak = dict(base)
    chosen_leak["negative_pool"] = list(base["negative_pool"])
    chosen_leak["negative_pool"][0] = base["chosen"]
    invalid_rows.append(chosen_leak)
    wrong_member = dict(base)
    wrong_member["negative_pool"] = list(base["negative_pool"])
    wrong_member["negative_pool"][-1] = "not-in-slate"
    invalid_rows.append(wrong_member)
    for row in invalid_rows:
        try:
            preference_rank_view(
                [row], preference_neg_num=3, rank_neg_num=19, slate_size=20
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid full slate was accepted")


def test_v2_data_recovers_full_19_item_slate_from_frozen_k3_pool():
    row = _row()
    row["candidates"] = row["candidates"][:19]
    row["negative_pool"] = [
        value for value in row["candidates"] if value != row["chosen"]
    ][:3]
    converted = preference_rank_view(
        [row],
        preference_neg_num=3,
        rank_neg_num=19,
        slate_size=20,
        min_slate_size=19,
    )[0]
    assert converted["actual_slate_size"] == 19
    assert converted["response_mask"] == [True] * 19 + [False]
    assert [converted[f"rejected{index}"] for index in range(1, 4)] == row[
        "negative_pool"
    ]
    valid = [converted[f"rejected{index}"] for index in range(1, 19)]
    assert set(valid) == set(row["candidates"]) - {row["chosen"]}
    assert converted["rejected19"] == row["chosen"]

    full = _row()
    summary = validate_tokenized_full_slates(
        [row, full],
        ToyTokenizer(),
        slate_size=20,
        rank_neg_num=19,
        preference_neg_num=3,
        min_slate_size=19,
        max_response_length=32,
    )
    assert summary["slate_size_distribution"] == {"19": 1, "20": 1}
    assert summary["rank_negative_count_range"] == [18, 19]


def test_v2_tokenized_slates_require_unique_complete_untruncated_events():
    row = _row()
    summary = validate_tokenized_full_slates(
        [row],
        ToyTokenizer(),
        slate_size=20,
        rank_neg_num=19,
        max_response_length=32,
    )
    assert summary["n_examples"] == 1
    assert summary["slate_size"] == 20
    collision_titles = row["candidates"][:2]
    try:
        validate_tokenized_full_slates(
            [row],
            ToyTokenizer(collisions=collision_titles),
            slate_size=20,
            rank_neg_num=19,
            max_response_length=32,
        )
    except ValueError as error:
        assert "collide" in str(error)
    else:
        raise AssertionError("Token collision was accepted")
    try:
        validate_tokenized_full_slates(
            [row],
            ToyTokenizer(long_title=row["candidates"][3]),
            slate_size=20,
            rank_neg_num=19,
            max_response_length=8,
        )
    except ValueError as error:
        assert "truncated" in str(error)
    else:
        raise AssertionError("Truncated response was accepted")


def test_v2_effective_adapter_config_handles_string_targets_and_hashes_source(tmp_path: Path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = adapter / "adapter_config.json"
    config.write_text(
        json.dumps(
            {
                "r": 32,
                "lora_alpha": 8,
                "lora_dropout": 0.1,
                "target_modules": "q_proj",
                "peft_type": "LORA",
            }
        ),
        encoding="utf-8",
    )
    loaded = load_effective_adapter_config(adapter)
    assert loaded["target_modules"] == ["q_proj"]
    assert len(loaded["adapter_config_sha256"]) == 64
    first = loaded["adapter_config_sha256"]
    config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert load_effective_adapter_config(adapter)["adapter_config_sha256"] != first


def test_v2_support_catalog_is_content_bound_and_covers_every_slate(tmp_path: Path):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    titles = _row()["candidates"]
    (artifact / "catalog.json").write_text(
        json.dumps({"titles": titles}), encoding="utf-8"
    )
    manifest = {"catalog_definition": "observed-title union over frozen splits"}
    _, legacy = resolve_support_catalog(
        support_catalog_path="",
        support_catalog_scope="",
        artifact_dir=artifact,
        artifact_manifest=manifest,
        rows=[_row()],
    )
    assert legacy["scope"] == "observed_union"
    assert legacy["authoritative_ex_ante"] is False
    external = tmp_path / "catalog_ex_ante.json"
    external.write_text(
        json.dumps({"titles": [*titles, "another-known-item"]}), encoding="utf-8"
    )
    catalog, formal = resolve_support_catalog(
        support_catalog_path=str(external),
        support_catalog_scope="authoritative_ex_ante",
        artifact_dir=artifact,
        artifact_manifest=manifest,
        rows=[_row()],
    )
    assert len(catalog) == 21
    assert formal["authoritative_ex_ante"] is True
    assert len(formal["sha256"]) == 64
    broken = dict(_row())
    broken["candidates"] = [*titles[:-1], "unknown-item"]
    try:
        resolve_support_catalog(
            support_catalog_path=str(external),
            support_catalog_scope="authoritative_ex_ante",
            artifact_dir=artifact,
            artifact_manifest=manifest,
            rows=[broken],
        )
    except ValueError as error:
        assert "absent" in str(error)
    else:
        raise AssertionError("An incomplete support catalog was accepted")


def test_v2_mass_calibration_is_bound_to_sft_artifact_and_source_files(tmp_path: Path):
    scores = tmp_path / "candidate_scores.jsonl"
    metrics = tmp_path / "metrics.json"
    records = [
        {
            "id": f"validation-{row_index}",
            "candidate_scores": [
                {
                    "title": f"item-{row_index}-{candidate_index}",
                    "policy_logp_sum_including_eos": math.log(0.8 / size),
                }
                for candidate_index in range(size)
            ],
        }
        for row_index, size in enumerate((19, 20))
    ]
    scores.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    summary = summarize(records, slate_size=20, min_slate_size=19)
    metrics_payload = {
        "result_family": "candidate_ranking",
        "protocol": "candidate_ranking",
        "split": "validation",
        "formal_evaluation_eligible": True,
        "n_examples": 2,
        "dataset": "movielens",
        "policy_adapter_sha256": "a" * 64,
        "training_artifact_content_sha256": "b" * 64,
        "candidate_size_distribution": {"19": 1, "20": 1},
        "scoring_parameters": {
            "score": (
                "response_total_logp_including_eos_without_length_normalization"
            ),
            "score_batching": "prompt_slate",
            "score_batch_size": 20,
            "score_batch_size_semantics": "maximum_prompt_slate_width",
            "prompt_slate_padding": (
                "chosen_copy_to_fixed_capacity_discarded_after_forward"
            ),
            "load_in_4bit": True,
        },
        "output_integrity": {
            "candidate_scores_jsonl_sha256": sha256_file(scores)
        },
    }
    metrics.write_text(json.dumps(metrics_payload), encoding="utf-8")
    calibration = tmp_path / "calibration.json"
    calibration_payload = bind_ranking_source(
        summary,
        candidate_scores_path=scores,
        metrics_path=metrics,
        slate_size=20,
    )
    calibration.write_text(json.dumps(calibration_payload), encoding="utf-8")
    expected_mean = float(summary["mean_mass_nll_nats"])
    bound = validate_mass_calibration(
        calibration,
        slate_size=20,
        min_slate_size=19,
        expected_slate_size_distribution={"19": 1, "20": 1},
        selected_budget_nats=expected_mean,
        budget_selection_rule="preserve_sft_validation_mean",
        sft_adapter_sha256="a" * 64,
        training_artifact_content_sha256="b" * 64,
        load_in_4bit=True,
    )
    assert bound["selected_budget_nats"] == expected_mean
    assert bound["budget_selection_rule"] == "preserve_sft_validation_mean"
    try:
        validate_mass_calibration(
            calibration,
            slate_size=20,
            min_slate_size=19,
            expected_slate_size_distribution={"19": 1, "20": 1},
            selected_budget_nats=expected_mean + 0.01,
            budget_selection_rule="preserve_sft_validation_mean",
            sft_adapter_sha256="a" * 64,
            training_artifact_content_sha256="b" * 64,
            load_in_4bit=True,
        )
    except ValueError as error:
        assert "preserve_sft_validation_mean" in str(error)
    else:
        raise AssertionError("A mismatched preserve-SFT-mean budget was accepted")
    forged = tmp_path / "forged_calibration.json"
    forged_payload = dict(calibration_payload)
    forged_payload["mean_mass_nll_nats"] = expected_mean + 0.1
    forged.write_text(json.dumps(forged_payload), encoding="utf-8")
    try:
        validate_mass_calibration(
            forged,
            slate_size=20,
            min_slate_size=19,
            expected_slate_size_distribution={"19": 1, "20": 1},
            selected_budget_nats=expected_mean + 0.1,
            budget_selection_rule="fixed_nats",
            sft_adapter_sha256="a" * 64,
            training_artifact_content_sha256="b" * 64,
            load_in_4bit=True,
        )
    except ValueError as error:
        assert "not reproduced" in str(error)
    else:
        raise AssertionError("A forged calibration summary was accepted")
    scores.write_text("changed\n", encoding="utf-8")
    try:
        validate_mass_calibration(
            calibration,
            slate_size=20,
            min_slate_size=19,
            expected_slate_size_distribution={"19": 1, "20": 1},
            selected_budget_nats=expected_mean,
            budget_selection_rule="preserve_sft_validation_mean",
            sft_adapter_sha256="a" * 64,
            training_artifact_content_sha256="b" * 64,
            load_in_4bit=True,
        )
    except ValueError as error:
        assert "changed" in str(error)
    else:
        raise AssertionError("A changed calibration source was accepted")
