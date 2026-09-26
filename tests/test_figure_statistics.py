"""Synthetic estimator tests; never used as empirical figure data."""
import unittest
import numpy as np
from paper_figures.statistics import cluster_mean, unconditional_exit_cdf


class FigureStatisticsTests(unittest.TestCase):
    def test_prompt_weighted_not_user_weighted(self):
        result = cluster_mean([0., 0., 0., 1.], ['a', 'a', 'a', 'b'], repetitions=1000)
        self.assertEqual(result['mean'], .25)
        self.assertEqual(result['n_clusters'], 2)

    def test_reproducibility(self):
        a = cluster_mean([.1, .2, .9], ['a', 'b', 'c'], repetitions=1000)
        b = cluster_mean([.1, .2, .9], ['a', 'b', 'c'], repetitions=1000)
        self.assertEqual(a, b)

    def test_single_cluster_not_false_uncertainty(self):
        self.assertIsNone(cluster_mean([.1, .9], ['a', 'a'])['ci95_low'])

    def test_cdf_all_examples_and_zero_to_one_based(self):
        x, y = unconditional_exit_cdf([{'exit_position': 0}, {'exit_position': 2},
                                      {'exit_position': None}, {'exit_position': None}], 4)
        np.testing.assert_allclose(x, [0, 1, 2, 3, 4])
        np.testing.assert_allclose(y, [0, .25, .25, .5, .5])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            cluster_mean([float('nan')], ['a'])
        with self.assertRaises(ValueError):
            unconditional_exit_cdf([{'exit_position': 4}], 4)


if __name__ == '__main__':
    unittest.main()
