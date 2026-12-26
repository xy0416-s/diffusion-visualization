import unittest

import numpy as np
from nearest import nearest, pair_curve, pair_features, pixels, binom_interval


class TestNearest(unittest.TestCase):
    def test_integer_exhaustive_and_tie(self):
        gallery = np.array([[5, 1], [6, 3], [5, 1], [4, 10]], dtype="u1")
        q = np.array([[5, 1], [0, 2], [7, 10]], dtype="u1")
        available = np.array([False, True, True, False])
        expected = ((q[:, None].astype("i4") - gallery.astype("i4"))**2).sum(-1)
        for block in (1, 3, 20):
            found = nearest(q, gallery, {"all": None, "part": available}, block)
            for label, sel in (("all", np.arange(4)), ("part", np.flatnonzero(available))):
                d, idx = found[label]
                np.testing.assert_array_equal(idx, sel[expected[:,sel].argmin(1)])
                np.testing.assert_array_equal(d, expected[:,sel].min(1))

    def test_vp_state_argmin(self):
        rng = np.random.default_rng(3)
        gallery = rng.integers(0, 256, size=(30, 20), dtype="u1")
        state = rng.normal(size=(6, 20))
        for factor in (.03, .9):
            ref = ((state[:,None,:] - factor*(gallery.astype("f8") / 127.5-1))**2).sum(-1)
            d, idx = nearest((state/factor + 1)*127.5, gallery, {"a": None}, 7)["a"]
            np.testing.assert_equal(idx, ref.argmin(1))
            np.testing.assert_allclose(d*(factor/127.5)**2,ref.min(1))

    def test_different_root_chance_and_bootstrap_multiplicity(self):
        ids = np.array([[0, 0], [0, 2], [1, 2]])
        ok = np.ones_like(ids, dtype=bool)
        w, c = pair_features(ids, ok)
        counts = np.array([[1,1,1],[2,1,0]])
        within, chance, excess = pair_curve(w, c, counts)
        self.assertAlmostEqual(within[0], 1/3)
        self.assertAlmostEqual(chance[0], 1/4)
        self.assertAlmostEqual(within[1], 2/3)
        self.assertAlmostEqual(chance[1], 1/2)
        np.testing.assert_allclose(excess, within-chance)
        w, c = pair_features(ids, np.zeros_like(ok))
        self.assertFalse(w.any() or c.any())

    def test_quantization_and_boundary(self):
        np.testing.assert_equal(pixels(np.array([-1., 0., 1.])), [0,128,255])
        self.assertEqual(binom_interval(0, 64)[0], 0)
        self.assertGreater(binom_interval(0, 64)[1], 0)
        with self.assertRaises(ValueError):
            pixels(np.array([1.01]))


if __name__ == "__main__":
    unittest.main()
