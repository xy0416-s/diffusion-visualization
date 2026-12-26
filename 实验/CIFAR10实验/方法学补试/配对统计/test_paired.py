import unittest

import numpy as np
from paired import counts, holm, permutation_p, root_stats, strat_draw


class PairedStatsTests(unittest.TestCase):
    def test_exclude_same_original_root_even_if_selected_twice(self):
        z = np.array([[1, 1, 0], [0, 0, 1], [0, 0, 0]])
        w = np.array([[2, 1, 3]])
        prob, same = counts(z, 2)
        obs, base, extra = root_stats(prob, same, w)
        idx = np.repeat(np.arange(3), w[0])
        brute = np.mean([np.mean(z[i, :, None] == z[j, None, :]) for i in idx for j in idx if i != j])
        self.assertAlmostEqual(float(base[0]), brute)
        self.assertAlmostEqual(float(obs[0]), np.mean(same[idx]))
        self.assertAlmostEqual(float(extra[0]), float(obs[0]) - brute)

    def test_single_root_is_undefined(self):
        prob, same = counts(np.array([[0, 0], [0, 1]]), 2)
        with self.assertRaises(ValueError):
            root_stats(prob, same, np.array([[2, 0]]))

    def test_stratified_mean_keeps_fixed_class_weights(self):
        y = np.array([0, 0, 1])
        got = strat_draw(np.array([0.0, 0.0, 1.0]), y, 300, np.random.default_rng(100))
        np.testing.assert_allclose(got, np.full(300, 1/3))

    def test_permutation_constant_labels_and_holm(self):
        got = permutation_p(np.zeros((3, 2, 6, 4), dtype=int), 49, np.random.default_rng(29))
        np.testing.assert_array_equal(got, np.ones((3, 2)))
        np.testing.assert_allclose(holm([1, .005, .1, .01]), [1, .02, .2, .03])


if __name__ == "__main__":
    unittest.main()
