"""Regression tests for axis order and the chance comparison."""
import unittest
import numpy as np
from chance import summarize
from occlude import tile_contributions, summaries


class TestSpatial(unittest.TestCase):
    def test_random_reference_with_tied_and_skewed_drops(self):
        drops = np.array([[2, 2, 0, 0], [0, 0, 0, 5], [1, 1, 1, 1]], dtype=float)
        response = np.array([[2, 1, 0, 0], [0, 0, 0, 2], [3, 2, 1, 0]], dtype=float)
        stats = summarize(drops, response)
        self.assertEqual(stats["images_with_tied_maximum"], 2)
        self.assertEqual(stats["maximum"]["observed"], 3)
        self.assertEqual(stats["maximum"]["expected"], 1.75)
        self.assertEqual(stats["maximum"]["null_upper"], .125)
        self.assertEqual(stats["above_row_mean"]["expected"], .75)
        self.assertEqual(stats["neutral"], 1)

    def test_weight_pullback_and_axis_order(self):
        a = np.zeros((1, 2, 16, 16))
        a[0, 1, 3, 14] = 64
        mean = np.zeros(8)
        w = np.arange(8).reshape(1, 8)
        effect = tile_contributions(a, w, mean).reshape(4,4)
        self.assertEqual(effect[0, 3], 5)
        self.assertEqual(effect.sum(), 5)
        self.assertEqual(np.count_nonzero(effect), 1)

    def test_same_effect_for_all_masks(self):
        y = np.repeat(np.arange(10), 40)
        s = np.tile(np.arange(10.), (len(y), 1))
        m = np.repeat(s[:, None, :], 16, axis=1) + 3
        r = summaries(y, s, m, np.zeros((len(y), 16)), (y+1)%10)
        for row in r:
            self.assertEqual(row["delta_vs_uniform"], 0)
            self.assertEqual(row["mean_margin_drop"], 0)


if __name__ == "__main__":
    unittest.main()
