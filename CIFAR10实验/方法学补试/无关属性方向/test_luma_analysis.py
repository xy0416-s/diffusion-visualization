import importlib.util
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("paired_luma_analysis", Path(__file__).with_name("analyze.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
bootstrap_draws, estimate, intersection_positions = analysis.bootstrap_draws, analysis.estimate, analysis.intersection_positions
paired_parts, rgb_luma, summarize = analysis.paired_parts, analysis.rgb_luma, analysis.summarize


class TestPairedDesign(unittest.TestCase):
    def test_brightness_units_and_channel_weights(self):
        x=np.zeros((4,3,32,32))
        x[0]=-1
        x[1]=1
        x[2]=-1
        x[2,0]=1
        np.testing.assert_allclose(rgb_luma(x), [0,1,.2126,.5])

    def test_index_order_and_duplicate_rejection(self):
        np.testing.assert_array_equal(intersection_positions([3,4,7],[7,3]),[2,0])
        with self.assertRaises(ValueError): intersection_positions([7,7],[7])

    def test_strata_preserved_and_paired_interval(self):
        d=bootstrap_draws(64,True,{"seed":83,"replicates":1000})
        self.assertTrue((d[:,:32]<32).all() and (d[:,32:]>=32).all())
        self.assertEqual(estimate(np.repeat([0.,1.],32), d)["ci95"],[.5,.5])

    def test_signs_and_random_direction_comparison(self):
        x=np.zeros((2,3,3,32,32))
        x[1]+=.4
        p=np.zeros((2,3,10))
        p[0,:,0]=1
        p[1,:,8]=1
        changing=paired_parts(p,x)
        stable=paired_parts(np.stack([p[0],p[0]]), np.stack([x[0],x[0]]))
        summary,rows=summarize([changing,stable,stable,stable,changing],np.arange(3),np.arange(3),False,
                               {"seed":4,"replicates":20})
        self.assertEqual(summary["directions"]["category"]["plane_to_ship"],3)
        self.assertEqual(summary["paired_contrasts"]["target_category_minus_brightness"]["mean"],0.)
        self.assertEqual(rows[0]["target_brightness_minus_random"],2.)
        self.assertAlmostEqual(summary["paired_contrasts"]["luma_brightness_minus_random"]["mean"],.2)


if __name__=="__main__":
    unittest.main()
