import unittest

import numpy as np
import torch

from report import agreement, texture
from sampling import scheduler


class TestAudit(unittest.TestCase):
    def test_texture_axes_and_checkerboard(self):
        x=np.zeros((1,3,32,32),dtype=np.float32)
        np.testing.assert_array_equal(texture(x),np.zeros((1,4)))
        x[:,:,:,1::2]=1
        np.testing.assert_allclose(texture(x),[[1,0,.5,1]],atol=1e-7)

    def test_branch_pairs_and_chance(self):
        labels=np.array([[0,0,0,1],[1,1,1,0]])
        ix=np.array([[0,1],[1,0],[0,0]])
        a,ch,exc,bs=agreement(labels,ix)
        self.assertAlmostEqual(a,.5)
        self.assertAlmostEqual(ch,.5)
        self.assertAlmostEqual(exc,0.)
        # Resampling both copies of the same root changes the marginal.
        np.testing.assert_allclose(bs,[0.,0.,-.125])

    def test_schedule_and_variance(self):
        a,b=(scheduler(50,v) for v in ("fixed_small","fixed_large"))
        np.testing.assert_array_equal(a.timesteps.numpy(),b.timesteps.numpy())
        t,prev=20,0
        ratio=(1-a.alphas_cumprod[t])/(1-a.alphas_cumprod[prev])
        torch.testing.assert_close(b._get_variance(t)/a._get_variance(t),ratio)
        self.assertGreater(ratio.item(),40.)
