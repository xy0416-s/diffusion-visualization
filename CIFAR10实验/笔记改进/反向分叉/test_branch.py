import unittest

import numpy as np

from analyze import B, N, stats


class BranchStatistics(unittest.TestCase):
    def setUp(self):
        self.idx = np.random.default_rng(9).integers(N, size=(100, N))

    def test_constant_predictor_has_no_excess(self):
        row, boots, _ = stats(np.zeros((N, B), dtype=int), self.idx)
        self.assertEqual(row["agreement"], 1)
        self.assertEqual(row["chance"], 1)
        self.assertEqual(row["excess"], 0)
        np.testing.assert_equal(boots, 0)

    def test_identical_within_root_two_balanced_classes(self):
        labels = np.repeat((np.arange(N) % 2)[:, None], B, axis=1)
        row, _, _ = stats(labels, self.idx)
        self.assertEqual(row["excess"], .5)
        self.assertAlmostEqual(row["distinct_root_chance"], (N/2-1)/(N-1))

    def test_four_different_labels_per_root(self):
        labels = np.tile(np.arange(B), (N, 1))
        row, _, _ = stats(labels, self.idx)
        self.assertEqual(row["agreement"], 0)
        self.assertEqual(row["excess"], -.25)


if __name__ == "__main__":
    unittest.main()
