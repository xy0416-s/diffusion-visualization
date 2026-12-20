"""CPU-only checks for archived cohort matching and probability-free controls."""
import unittest

import numpy as np

from run_control import BATCHES, DOSES, SIGNS, SUFFIX, WINDOW, batch_indices, load_roots


class MatchedReplayTests(unittest.TestCase):
    def test_padding_retains_real_root_order(self):
        ix = batch_indices(114)
        np.testing.assert_array_equal(ix[:114], np.arange(114))
        np.testing.assert_array_equal(ix[114:], np.full(14,113))
        np.testing.assert_array_equal(batch_indices(64),np.arange(64))

    def test_all_archived_sources_and_distinct_seeds(self):
        origins=[]
        suffix=[]
        for cohort,n in zip(BATCHES,(64,64,114)):
            roots=load_roots(cohort)
            self.assertEqual(roots.neutral.shape,(n,3,32,32))
            self.assertEqual(roots.states.shape,roots.neutral.shape)
            self.assertEqual(len(roots.trace),25)
            origins.extend(roots.origins.tolist())
            suffix.extend(roots.suffix.tolist())
        self.assertEqual(len(set(origins)),len(origins))
        self.assertEqual(len(set(suffix)),len(suffix))
        self.assertFalse(set(origins)&set(suffix))

    def test_dose_and_time_grid(self):
        self.assertEqual(SIGNS,(-1,1))
        self.assertEqual(DOSES,dict(original=(.5,1.,2.),first=(1.,),repeat=(1.,)))
        self.assertEqual(tuple(WINDOW),tuple(range(480,199,-20)))
        self.assertEqual(SUFFIX,tuple(range(480,-1,-20)))


if __name__=="__main__":
    unittest.main()
