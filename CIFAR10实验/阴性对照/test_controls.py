"""Fast checks of the control labels and paired uncertainty calculation."""
import unittest

import numpy as np

from probes import N, ORDER, PAIRS, PRETRAINED, RANDOM, SIZES, TEST, fit_labels, summaries


class ControlTests(unittest.TestCase):
    def test_label_shuffling_uses_only_training_rows(self):
        truth = np.tile(np.arange(10), sum(SIZES) // 10)
        orig = truth.copy()
        labels = fit_labels(truth, shuffle_seed=801)
        self.assertEqual(len(labels), TEST)
        self.assertFalse(np.array_equal(labels[:N], truth[:N]))
        np.testing.assert_array_equal(np.bincount(labels[:N]), np.bincount(truth[:N]))
        np.testing.assert_array_equal(labels[N:], truth[N:TEST])
        np.testing.assert_array_equal(truth, orig)
        np.testing.assert_array_equal(labels, fit_labels(truth, shuffle_seed=801))
        np.testing.assert_array_equal(fit_labels(truth), orig[:TEST])

    def test_paired_intervals_compare_on_identical_examples(self):
        truth = np.arange(10)
        predictions = {name: truth.copy() for name in ORDER}
        predictions[RANDOM[0]] = (truth + 1) % 10
        scores, intervals = summaries(predictions, truth, {k: 1 for k in ORDER})
        self.assertEqual(len(scores), len(ORDER))
        self.assertEqual(len(intervals), len(PAIRS))
        for r in intervals:
            expected = float(r["first"] == PRETRAINED and r["second"] == RANDOM[0])
            np.testing.assert_array_equal([r["delta"], r["lo95"], r["hi95"]], [expected] * 3)


if __name__ == "__main__":
    unittest.main()
