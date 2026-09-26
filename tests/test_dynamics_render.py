"""Synthetic renderer fixtures only; never exported as paper evidence or files."""
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from paper_figures import dynamics_render as render


def synthetic_stat(mean, low=None, high=None):
    return {"mean": mean, "ci95_low": mean * .8 if low is None else low,
            "ci95_high": mean * 1.2 if high is None else high,
            "source": "synthetic renderer test; not experimental evidence"}


def synthetic_motivation():
    return {
        "dataset": "movielens", "seed": 7, "split": "validation", "n_examples": 12,
        "catalog_scope": "observed_union", "budget_nats": .0084,
        "highlight_lambda": .03, "pending": [], "warnings": [],
        "ablations": [
            {"key": f"synthetic_{i}", "label": label, "batch": 16,
             "mass_nll": synthetic_stat(mass), "greedy": synthetic_stat(violation),
             "sample10": synthetic_stat(violation * 1.1)}
            for i, (label, mass, violation) in enumerate([
                ("S-DPO", 3., .45), ("+ Prefix", .2, .018),
                ("Prefix\n+ Mass", .04, .006), ("+ LPR\n(0.1)", .02, .007)])],
        "sweep": [{"lambda_rank": weight, "accuracy": synthetic_stat(accuracy, .6, .7),
                   "batch": 32}
                  for weight, accuracy in ((.01, .6518), (.03, .6556), (.05, .6473))],
    }


class DynamicsRendererTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def construct_without_export(self, function, data):
        captured = []

        def inspect(fig, output, stem):
            self.assertAlmostEqual(fig.get_figwidth(), 5.5)
            fig.canvas.draw()
            captured.append(fig)
            return []

        with patch.object(render, "_save_figure", side_effect=inspect) as save:
            with patch("matplotlib.figure.Figure.savefig", side_effect=AssertionError(
                    "Synthetic tests must never write figure artifacts")):
                self.assertEqual(function(data, Path("synthetic-do-not-create")), [])
        save.assert_called_once()
        return captured[0]

    def test_positive_support_and_violation_use_log_axes(self):
        fig = self.construct_without_export(render.motivation_figure, synthetic_motivation())
        self.assertEqual([ax.get_yscale() for ax in fig.axes], ["log", "log", "linear"])
        self.assertTrue(all("log scale" in [t.get_text() for t in ax.texts] for ax in fig.axes[:2]))
        texts = [t.get_text() for t in fig.texts]
        self.assertTrue(any("MovieLens" in t for t in texts))
        self.assertTrue(any("validation-selected" in t for t in texts))
        self.assertFalse(any("user-selected" in t for t in texts))
        self.assertTrue({"65.18", "65.56", "64.73"}.issubset(
            {t.get_text() for t in fig.axes[2].texts}))

    def test_zero_mean_and_interval_remain_on_linear_axes(self):
        data = synthetic_motivation()
        data["ablations"][0]["mass_nll"] = synthetic_stat(0., 0., .02)
        data["ablations"][0]["greedy"] = synthetic_stat(0., 0., .02)
        fig = self.construct_without_export(render.motivation_figure, data)
        self.assertEqual([ax.get_yscale() for ax in fig.axes[:2]], ["linear", "linear"])
        for ax in fig.axes[:2]:
            self.assertIn("linear scale", [t.get_text() for t in ax.texts])
            self.assertTrue(any(0. in line.get_ydata() for line in ax.lines))
            self.assertLessEqual(ax.get_ylim()[0], 0.)

    def test_zero_ci_lower_bound_prevents_log_even_for_positive_mean(self):
        data = synthetic_motivation()
        data["ablations"][0]["greedy"] = synthetic_stat(.1, 0., .2)
        fig = self.construct_without_export(render.motivation_figure, data)
        self.assertEqual(fig.axes[0].get_yscale(), "log")
        self.assertEqual(fig.axes[1].get_yscale(), "linear")

    def test_zero_budget_is_not_hidden_by_log_axis(self):
        data = synthetic_motivation()
        data["budget_nats"] = 0.
        fig = self.construct_without_export(render.motivation_figure, data)
        self.assertEqual(fig.axes[0].get_yscale(), "linear")
        self.assertLessEqual(fig.axes[0].get_ylim()[0], 0.)

    def test_percentile_ci_can_exclude_mean_without_being_changed(self):
        fig, ax = plt.subplots()
        stat = synthetic_stat(.2, .3, .4)
        self.assertEqual(render._interval(stat, 100), (30., 40.))
        render._point(ax, 2., stat, color="#477FAD", scale=100)
        fig.canvas.draw()
        np.testing.assert_allclose(ax.collections[0].get_segments()[0], [[2., 30.], [2., 40.]])
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), [20.])

    def test_reversed_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ordered endpoints"):
            render._interval(synthetic_stat(.2, .4, .3))

    def test_research_preserves_nonuniform_actual_steps(self):
        data = {"dataset": "synthetic", "catalog_scope": "observed_union", "seed": 7,
                "curves": [{"label": "Synthetic DPO", "training_k": 1,
                            "points": [{"step": step, "margin": synthetic_stat(margin),
                                        "accuracy": synthetic_stat(.6),
                                        "slate_mass": synthetic_stat(.3),
                                        "greedy": synthetic_stat(.2)}
                                       for step, margin in ((0, 0.), (25, .1), (80, .2))]}]}
        fig = self.construct_without_export(render.research_figure, data)
        self.assertEqual(len(fig.axes), 4)
        for ax in fig.axes:
            np.testing.assert_allclose(ax.lines[0].get_xdata(), [0., 25., 80.])
            self.assertTrue(any(line.get_marker() == "s" and 0. in line.get_xdata()
                                for line in ax.lines))

    def test_raw_training_and_validation_logs_render_separately(self):
        values = {"loss_train": [[10, .8], [30, .6]], "loss_eval": [[20, .7], [40, .5]],
                  "chosen_train": [[10, .1], [30, .3]], "chosen_eval": [[20, .2], [40, .4]],
                  "rejected_train": [[10, -.1], [30, -.3]],
                  "rejected_eval": [[20, -.2], [40, -.4]]}
        data = {"dataset": "synthetic", "seed": 7,
                "curves": [{"label": f"Synthetic K={k}", "training_k": k, "values": values}
                           for k in (1, 3)]}
        fig = self.construct_without_export(render.log_figure, data)
        self.assertEqual(len(fig.axes), 4)
        self.assertEqual([len(ax.lines) for ax in fig.axes], [2, 2, 4, 4])
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), [10., 30.])
        np.testing.assert_allclose(fig.axes[0].lines[1].get_xdata(), [20., 40.])
        self.assertLess(fig.axes[0].lines[0].get_alpha(), fig.axes[0].lines[1].get_alpha())

    def test_empty_and_missing_results_are_explicit_not_zero(self):
        for function in (render.research_figure, render.motivation_figure, render.log_figure):
            with self.subTest(function=function.__name__):
                fig = self.construct_without_export(function, {"dataset": "synthetic"})
                self.assertTrue(any("not evaluated" in t.get_text().lower() or
                                    "not logged" in t.get_text().lower()
                                    for ax in fig.axes for t in ax.texts))
                self.assertTrue(all(not ax.lines for ax in fig.axes))

    def test_missing_decoder_is_labeled_and_not_replaced(self):
        data = synthetic_motivation()
        data["ablations"][1]["greedy"] = None
        fig = self.construct_without_export(render.motivation_figure, data)
        self.assertIn("Greedy: Not evaluated", [t.get_text() for t in fig.axes[1].texts])


if __name__ == "__main__":
    unittest.main()
