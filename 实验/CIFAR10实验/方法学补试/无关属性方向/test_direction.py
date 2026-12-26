import unittest
import numpy as np
import torch
from direction import bright_dark, matched_vector


class Tests(unittest.TestCase):
    def test_same_image_constant_offset(self):
        x=torch.linspace(-1,1,30).reshape(1,3,2,5)
        hi,lo=bright_dark(x)
        torch.testing.assert_close(hi-lo,torch.full_like(x,.4))
        torch.testing.assert_close((hi+lo)/2,.8*x)
        self.assertGreaterEqual(float(lo.min()),-1)
        self.assertLessEqual(float(hi.max()),1)

    def test_norm_and_orientation(self):
        train=np.array([[2,4],[4,2]],dtype='float32')
        candidate=np.array([-3,4],dtype='float32')
        raw,unit,vec=matched_vector(train,candidate)
        np.testing.assert_array_equal(raw,[3.,3.])
        self.assertAlmostEqual(float(np.linalg.norm(vec)),5.,places=5)
        self.assertGreater(float(unit@raw),0)
        self.assertGreater(abs(float(unit@candidate)),0)

    def test_degenerate_input(self):
        with self.assertRaises(ValueError):
            matched_vector(np.zeros((4,2)),np.ones(2))


if __name__=='__main__':
    unittest.main()
