"""Tests that exercise the estimand, dose sign, window and control matching."""
import unittest

import numpy as np
import torch
from analyze import summarize
from intervene import Edit, WINDOW, train_directions


class TestIntervention(unittest.TestCase):
    def test_window_and_scale(self):
        vec=np.random.default_rng(0).standard_normal((256,2,2)).astype(np.float32)
        h=torch.zeros((2,256,16,16))
        e=Edit(vec,-.5)
        e.time=500
        self.assertIs(e(None,None,h),h)
        e.time=480
        updated=e(None,None,h)
        np.testing.assert_allclose(torch.nn.functional.adaptive_avg_pool2d(updated,2)[0].numpy(),-.5*vec,atol=3e-6)
        self.assertEqual(e.coverage,{480:2})
        e.time=180
        self.assertIs(e(None,None,h),h)
        self.assertEqual(len(WINDOW),15)

    def test_preserved_vector_norm(self):
        vectors,scale=train_directions()
        norms=np.linalg.norm(vectors.reshape(4,-1),axis=1)
        np.testing.assert_allclose(norms,norms[0],rtol=1e-6)
        self.assertGreater(scale["t100"]["one_dose_in_all_sd"], 3.5)
        self.assertLess(scale["t100"]["one_dose_in_all_sd"], 3.53)

    def test_paired_contrast_and_transitions(self):
        n=8
        b=np.zeros((n,3,2,2))
        imgs=np.zeros((4,3,2,*b.shape))
        prob=np.full((4,3,2,n,10),.01)
        prob[:,:,:,:,0]=.91
        prob[0,:,1,:,0],prob[0,:,1,:,8]=.01,.91
        base=prob[0,0,0]
        tables=summarize([prob,prob,prob],[base,base,base],imgs,b)
        primary=next(r for r in tables["contrasts.csv"] if r["evaluator"]=="ResNet"
                     and r["comparison"]=="candidate_minus_mean_random"
                     and r["dose"]==1 and r["metric"]=="ship_minus_plane")
        self.assertAlmostEqual(primary["mean"],1.8)
        self.assertAlmostEqual(primary["low95"],1.8)
        transition=next(r for r in tables["transitions.csv"] if r["evaluator"]=="ResNet" and r["dose"]==1
                       and r["direction"]=="ship_minus_plane")
        self.assertEqual(transition["airplane_to_ship"],n)
        self.assertEqual(transition["ship_to_airplane"],0)


if __name__=="__main__":
    unittest.main()
