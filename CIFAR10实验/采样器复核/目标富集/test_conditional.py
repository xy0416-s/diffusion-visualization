import unittest

import numpy as np

from conditional import N, POOL, select


class SelectionTests(unittest.TestCase):
    def test_selection_depends_only_on_neutral_scores_and_fixed_order(self):
        a = np.zeros((POOL, 10))
        a[:POOL//2, 0] = .8
        a[POOL//2:, 8] = .8
        a[12, 0] = a[132, 8] = .95
        result = select(a)
        self.assertEqual(result[0], 12)
        self.assertEqual(result[N], 132)
        self.assertEqual(len(set(result)), 2*N)
        np.testing.assert_array_equal(result[1:13], np.arange(12))
        self.assertTrue((result[:N] < POOL//2).all())
        self.assertTrue((result[N:] >= POOL//2).all())

    def test_insufficient_strata_stop(self):
        with self.assertRaises(ValueError):
            select(np.zeros((POOL, 10)))


if __name__ == "__main__":
    unittest.main()
