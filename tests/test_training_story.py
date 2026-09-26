"""Scientific meanings/provenance checks; synthetic fixtures are never figure data."""
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from paper_figures.dynamics import validate_sweep, paired_ranking, verify_calibration_reference
from paper_figures.evidence import EvidenceError
from scripts.plot_training_story import parse_args, caption


def config(weight):
    return dict(lambda_rank=weight, rank_loss="policy_listnet", rank_temperature=1.,
                slate_mass_mode="dual", slate_mass_scope="current_slate", slate_mass_budget=.008,
                support_source="on_policy", lambda_support=.03, neg_num=3,
                effective_global_batch_size=32, batch_size=2, gradient_accumulation_steps=16,
                seed=1958, max_train_samples=0, support_catalog_provenance={"sha256": "frozen", "scope": "observed_union"})


class SweepAuditTests(unittest.TestCase):
    def test_one_factor_valid(self):
        validate_sweep([config(.01), config(.03)], [.01, .03], .008)

    def test_folder_cannot_change_true_weight(self):
        with self.assertRaises(EvidenceError):
            validate_sweep([config(.01), config(.05)], [.01, .03])

    def test_other_hyperparameters_cannot_vary(self):
        for field, changed in (("batch_size", 1), ("max_train_samples", 400),
                               ("slate_mass_dual_lr", .2), ("optimizer_name", "another"),
                               ("lr_scheduler_type", "different"), ("effective_adapter_config", {"r": 64})):
            a, b = config(.01), config(.03)
            b[field] = changed
            with self.subTest(field=field), self.assertRaises(EvidenceError):
                validate_sweep([a, b], [.01, .03])

    def test_budget_not_generic_threshold(self):
        with self.assertRaises(EvidenceError):
            validate_sweep([config(.01)], [.01], .2)

    def test_prefix_support_must_remain(self):
        c = config(.01)
        c["lambda_support"] = 0
        with self.assertRaises(EvidenceError):
            validate_sweep([c], [.01])

    def test_slate_loss_must_remain(self):
        c = config(.01)
        c["slate_mass_scope"] = "negatives_only"
        with self.assertRaises(EvidenceError):
            validate_sweep([c], [.01])

    def test_catalog_not_interchangeable(self):
        a, b = config(.01), config(.03)
        b["support_catalog_provenance"]["sha256"] = "another"
        with self.assertRaises(EvidenceError):
            validate_sweep([a, b], [.01, .03])

    def test_calibration_identity(self):
        c = {"policy_adapter_sha256": "sft", "calibration_source": {"scoring_parameters": {"slots": 20}}}
        m = [{"scoring_parameters": {"slots": 20}}]
        verify_calibration_reference(c, "sft", m)
        with self.assertRaises(EvidenceError):
            verify_calibration_reference(c, "another-sft", m)
        with self.assertRaises(EvidenceError):
            verify_calibration_reference(c, "sft", [{"scoring_parameters": {"slots": 4}}])


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.a = [{"id": "a", "user_id": "u", "ground_truth_rank": 1},
                  {"id": "b", "user_id": "v", "ground_truth_rank": 2}]

    def test_pair_on_id_not_row_order(self):
        r = paired_ranking(self.a, self.a[::-1], seed=1958, repetitions=100)
        for value in r.values():
            self.assertEqual(value["mean"], 0.)
            self.assertEqual(value["ci95_low"], 0.)

    def test_identity_and_user_checks(self):
        b = copy.deepcopy(self.a)
        b[0]["user_id"] = "other"
        with self.assertRaises(EvidenceError):
            paired_ranking(self.a, b, seed=1958, repetitions=100)
        with self.assertRaises(EvidenceError):
            paired_ranking(self.a, self.a[:1], seed=1958, repetitions=100)

    def test_difference_direction(self):
        b = copy.deepcopy(self.a)
        b[0]["ground_truth_rank"] = 2
        r = paired_ranking(self.a, b, seed=1958, repetitions=100)
        self.assertEqual(r["accuracy"]["mean"], .5)


class StoryCliTests(unittest.TestCase):
    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            Path(d, "existing.txt").write_text("preserve")
            with self.assertRaises(SystemExit):
                parse_args(["--figure", "logs", "--output_dir", d])

    def test_problem_requires_measurements(self):
        with self.assertRaises(SystemExit):
            parse_args(["--figure", "problem", "--output_dir", "/tmp/not-authored-story"])

    def test_captions_do_not_impute(self):
        self.assertIn("Slate mass is not catalog mass", caption("problem"))
        self.assertIn("not pooled", caption("motivation"))
        self.assertIn("cannot alone establish", caption("logs"))


if __name__ == "__main__":
    unittest.main()
