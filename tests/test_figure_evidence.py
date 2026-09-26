"""Synthetic parser/formula checks; fixtures are never paper evidence."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from paper_figures.evidence import (
    EvidenceError, FIXED_PADDING, SCORE, check_compatible, discover,
    load_metrics, read_candidate_mass, read_greedy_exits, sha256_file,
)


class FigureEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def ranking(self, probabilities=(0.3, 0.1), log_scores=None, duplicate=False):
        directory = self.root / "ranking"
        directory.mkdir(exist_ok=True)
        logs = log_scores if log_scores is not None else [math.log(p) for p in probabilities]
        candidates = [{"title": str(i), "policy_logp_sum_including_eos": score,
                       "is_ground_truth": i == 0, "reference_logp_sum_including_eos": math.log(0.2),
                       "implicit_reward_beta_log_ratio": 0.1 * (score - math.log(0.2))}
                      for i, score in enumerate(logs)]
        row = {"id": "example", "user_id": "user", "ground_truth": "0", "candidate_scores": candidates}
        path = directory / "candidate_scores.jsonl"
        path.write_text(json.dumps(row) + "\n" + (json.dumps(row) + "\n" if duplicate else ""), encoding="utf-8")
        metrics = {"formal_evaluation_eligible": True, "n_examples": 2 if duplicate else 1,
                   "result_family": "candidate_ranking", "protocol": "candidate_ranking",
                   "candidate_size_distribution": {str(len(logs)): 2 if duplicate else 1},
                   "scoring_parameters": {"score": SCORE, "score_batching": "prompt_slate",
                       "score_batch_size": 20, "prompt_slate_padding": FIXED_PADDING,
                       "score_batch_size_semantics": "maximum_prompt_slate_width", "load_in_4bit": True},
                   "reward_diagnostic_protocol": {"beta": 0.1},
                   "output_integrity": {"candidate_scores_jsonl_sha256": sha256_file(path)}}
        (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        return directory

    def test_exact_mass_and_reference_margin(self):
        result = read_candidate_mass(self.ranking())[0]
        self.assertAlmostEqual(result["z_slate"], 0.4)
        self.assertAlmostEqual(result["outside_slate_risk"], 0.6)
        self.assertAlmostEqual(result["mass_nll"], -math.log(0.4))
        self.assertAlmostEqual(result["chosen_conditional_mass"], 0.75)
        self.assertAlmostEqual(result["raw_min_margin"], math.log(3))
        self.assertAlmostEqual(result["reward_min_margin"], 0.1 * math.log(3))

    def test_common_scaling_preserves_ranking_not_mass(self):
        original = read_candidate_mass(self.ranking())[0]
        scaled = read_candidate_mass(self.ranking((0.03, 0.01)))[0]
        self.assertAlmostEqual(scaled["chosen_conditional_mass"], original["chosen_conditional_mass"])
        self.assertAlmostEqual(scaled["raw_min_margin"], original["raw_min_margin"])
        self.assertAlmostEqual(scaled["reward_min_margin"], original["reward_min_margin"])
        self.assertAlmostEqual(scaled["z_slate"], 0.1 * original["z_slate"])

    def test_underflow_safe_logsumexp(self):
        result = read_candidate_mass(self.ranking(log_scores=[-1000.0, -1001.0]))[0]
        self.assertAlmostEqual(result["mass_nll"], 1000 - math.log1p(math.exp(-1)))
        self.assertAlmostEqual(result["chosen_conditional_mass"], 1 / (1 + math.exp(-1)))

    def test_tiny_overshoot_is_recorded(self):
        result = read_candidate_mass(self.ranking((0.50001, 0.50001)))[0]
        self.assertEqual(result["z_slate"], 1.0)
        self.assertEqual(result["outside_slate_risk"], 0.0)
        self.assertAlmostEqual(result["chosen_conditional_mass"], 0.5)
        self.assertTrue(result["warnings"])

    def test_invalid_mass_and_nan_rejected(self):
        for scores in ([0.0, 0.0], [float("nan"), -1.0]):
            with self.subTest(scores=scores), self.assertRaises(EvidenceError):
                read_candidate_mass(self.ranking(log_scores=scores))

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "Duplicate example id"):
            read_candidate_mass(self.ranking(duplicate=True))

    def test_hash_mismatch_rejected(self):
        directory = self.ranking()
        with (directory / "candidate_scores.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(EvidenceError, "matching metrics hash"):
            read_candidate_mass(directory)

    def test_old_batching_and_nonformal_rejected(self):
        for field, replacement in (("score_batching", "flat"), ("prompt_slate_padding", None)):
            directory = self.ranking()
            path = directory / "metrics.json"
            metrics = json.loads(path.read_text())
            metrics["scoring_parameters"][field] = replacement
            path.write_text(json.dumps(metrics))
            with self.assertRaises(EvidenceError):
                load_metrics(directory)
        metrics["formal_evaluation_eligible"] = False
        path.write_text(json.dumps(metrics))
        with self.assertRaisesRegex(EvidenceError, "formal"):
            load_metrics(directory)

    def test_csv_and_json_exit_index_parity(self):
        directory = self.root / "greedy"
        directory.mkdir()
        (directory / "metrics.json").write_text(json.dumps({"formal_evaluation_eligible": True,
            "n_examples": 3, "result_family": "free_generation", "protocol": "free_greedy"}))
        with (directory / "per_example.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "num_outputs", "first_exit_token_position_top1"])
            writer.writeheader()
            writer.writerows([{"id": str(i), "num_outputs": 1, "first_exit_token_position_top1": pos}
                              for i, pos in enumerate(["", 1, 9])])
        csv_results = read_greedy_exits(directory)
        (directory / "per_example.csv").unlink()
        rows = [{"id": str(i), "beams": [{"exit_position": pos, "exited": pos is not None}]}
                for i, pos in enumerate([None, 0, 8])]
        (directory / "predictions.jsonl").write_text("\n".join(map(json.dumps, rows)))
        self.assertEqual(csv_results, read_greedy_exits(directory))
        self.assertEqual(len(csv_results), 3)  # Non-exits remain in the CDF denominator.

    def test_compatibility_and_missing_sources(self):
        with self.assertRaisesRegex(EvidenceError, "split"):
            check_compatible([{"split": "validation"}, {"split": "test"}])
        with self.assertRaisesRegex(EvidenceError, "catalog_scope"):
            check_compatible([{"result_family": "free_generation", "catalog_scope": scope}
                              for scope in ("observed_union", "authoritative_ex_ante")])
        self.assertIsNone(read_candidate_mass(None))
        self.assertIsNone(read_greedy_exits(self.root / "missing"))

    def test_discovery_preference_and_registry(self):
        old = self.root / "mistral_movielens/seed1958/sft/validation_candidate_ranking"
        preferred = self.root / "PromptSlate20Ranking/mistral_movielens/seed1958/sft/validation_candidate_ranking"
        old.mkdir(parents=True)
        preferred.mkdir(parents=True)
        records = discover("movielens", 1958, self.root, self.root / "train")
        self.assertEqual(records["sft"]["ranking_dir"], preferred)
        self.assertEqual(len(records), 13)
        override = {"sft": {"ranking_dir": str(old)}}
        self.assertEqual(discover("movielens", 1958, self.root, self.root, registry=override)["sft"]["ranking_dir"], old.resolve())
        self.assertIsNone(records["sdpo_v2_compute_matched"]["ranking_dir"])


if __name__ == "__main__":
    unittest.main()

