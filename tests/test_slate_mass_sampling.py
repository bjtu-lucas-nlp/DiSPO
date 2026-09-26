import math

from scripts.validate_slate_mass_sampling import analyze_rows, exact_outside_risk, summarize_alignment


class ToyTokenizer:
    eos_token_id = 9

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [{"A": 1, "B": 2}[text]]}


def test_exact_mass_sampling_uses_token_events_including_eos():
    score_rows = [{
        "id": "x",
        "candidate_scores": [
            {"title": "A", "policy_logp_sum_including_eos": math.log(0.4)},
            {"title": "B", "policy_logp_sum_including_eos": math.log(0.3)},
        ],
    }]
    predictions = [{
        "id": "x",
        "user_id": "u",
        "candidates": ["A", "B"],
        "beams": [
            {"sample_index": 1, "token_ids_with_eos": [1, 9], "text": "A"},
            # Same decoded surface but no EOS: outside the theoretical event.
            {"sample_index": 2, "token_ids_with_eos": [1], "text": "A"},
            {"sample_index": 3, "token_ids_with_eos": [8, 9], "text": "X"},
        ],
    }]
    rows = analyze_rows(
        score_rows,
        predictions,
        ToyTokenizer(),
        max_response_length=8,
        expected_samples=3,
    )
    assert abs(exact_outside_risk(score_rows[0]) - 0.3) < 1e-12
    assert rows[0]["empirical_token_violation_rate"] == 2 / 3
    assert rows[0]["empirical_strict_text_violation_rate"] == 1 / 3
    assert rows[0]["token_vs_strict_disagreement_count"] == 1
    summary = summarize_alignment(rows, n_bins=1, bootstrap_samples=20, seed=1)
    assert summary["n_total_samples"] == 3
    assert summary["token_vs_decoded_strict_disagreement_rate"] == 1 / 3
