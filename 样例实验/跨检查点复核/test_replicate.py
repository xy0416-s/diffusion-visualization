"""Checks for paired resampling, data isolation and signed edit contrasts."""
import unittest
import numpy as np
from replicate import P, matched_pair_values, interval, summarize


class PairingTests(unittest.TestCase):
    def test_nested_shape_pair_preserves_repeats(self):
        n = P["test_images"]
        v = np.arange(3*n).reshape(3, n)
        np.testing.assert_allclose(matched_pair_values(v),
                                   [v[:, i:i+2].mean() for i in range(0, n, 2)])

    def test_interval_of_identical_paired_outputs_is_zero(self):
        draws = np.random.default_rng(42).integers(0, 15, (100, 15))
        self.assertEqual(interval(np.zeros(15), draws),
                         {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0})

    def test_paired_control_average_and_held_out_predictions(self):
        seed = P["reference_seed"]
        n, nr = P["test_images"], P["edit_roots"]
        y = np.tile([0, 1], n//2)
        a = dict(test_labels=y, seeds=np.array([seed]), times=np.array([16]))
        a[f"readout_score_{seed}"] = np.tile(2*y-1, (1, len(P["test_noise_seeds"]), 1))
        scores = np.zeros((4, 2, nr))
        scores[:, 1, :] = np.repeat([[.6], [.1], [.4], [.1]], nr, axis=1)
        for ev in ("logistic", "knn"):
            a[f"edit_scores_{ev}_{seed}"] = scores
            a[f"neutral_scores_{ev}_{seed}"] = np.zeros(nr)
        tables = summarize(a)
        self.assertEqual(tables["readout_accuracy.csv"][0]["mean"], 1.)
        for r in tables["edit_contrasts.csv"]:
            self.assertAlmostEqual(r["mean"], .4)
            self.assertAlmostEqual(r["ci95_low"], .4)
            self.assertAlmostEqual(r["random_mean_delta"], .2)


if __name__ == "__main__":
    unittest.main()
