import unittest

import numpy as np

from analyze import effect_from_probabilities, paired_ci
from replicate import cohorts


class ReplicationTests(unittest.TestCase):
    def test_score_difference_and_paired_random_contrast(self):
        p = np.zeros((4,2,3,10))
        p[0,1,:,8] = [0.6,0.5,0.4]
        p[0,0,:,0] = [0.3,0.5,0.0]
        p[1:,1,:,8] = 0.3
        diffs, effect = effect_from_probabilities(p)
        np.testing.assert_allclose(diffs[0], [0.9,1.0,0.4])
        np.testing.assert_allclose(effect,[0.6,0.7,0.1])

    def test_root_sampling_preserves_balanced_strata(self):
        bs = dict(seed=5401,draws=5000,ci=[0.025,0.975])
        x = np.r_[np.full(32,-1),np.full(32,1)]
        self.assertEqual(paired_ci(x,[np.arange(32),np.arange(32,64)],bs), [0,0])
        self.assertGreater(paired_ci(x,[np.arange(64)],bs)[1],0)

    def test_selection_prefers_target_breaks_ties_by_id(self):
        p = np.zeros((256,10))
        p[128:,8] = .25
        p[128:,0] = .1
        selected, control = cohorts(p)
        np.testing.assert_array_equal(selected, np.r_[0:32,128:160])
        np.testing.assert_array_equal(control,np.arange(64))


if __name__ == "__main__":
    unittest.main()
