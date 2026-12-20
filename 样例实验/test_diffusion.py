"""Behavioral checks for the toy experiment's diffusion and intervention logic."""

import json
import unittest
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from diffusion import Schedule, TinyDenoiser, make_shapes, reverse_step, sample
from shape_scores import background_check, fit_image_evaluators


class DiffusionChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)
        self.schedule = Schedule(32)
        self.model = TinyDenoiser(side=12, width=64).eval()

    def test_forward_sample_matches_closed_form(self):
        x = torch.randn(4, 144)
        noise = torch.randn_like(x)
        t = torch.tensor([0, 8, 16, 31])
        actual = self.schedule.add_noise(x, t, noise)
        ab = self.schedule.alpha_bar[t, None]
        torch.testing.assert_close(actual, ab.sqrt() * x + (1 - ab).sqrt() * noise)

    def test_oracle_noise_recovers_the_correct_posterior_mean(self):
        x = torch.rand(4, 144) * 2 - 1
        noise = torch.randn_like(x)
        t = 15
        xt = self.schedule.add_noise(x, torch.full((4,), t), noise)
        actual, predicted = reverse_step(xt, noise, t, self.schedule, torch.zeros_like(x))
        torch.testing.assert_close(predicted, x, atol=2e-6, rtol=2e-6)
        expected = self.schedule.mean_x0[t] * x + self.schedule.mean_xt[t] * xt
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_same_seed_and_zero_intervention_replay_exactly(self):
        baseline, _ = sample(self.model, self.schedule, 3, seed=51)
        edited, _ = sample(
            self.model, self.schedule, 3, seed=51,
            edit={"direction": torch.ones(64), "strength": 0.0, "window": (8, 16)},
        )
        torch.testing.assert_close(baseline, edited, atol=0, rtol=0)

    def test_clones_start_equal_but_have_independent_future_noise(self):
        initial = torch.randn(1, 144).repeat(4, 1)
        output, states = sample(self.model, self.schedule, 4, seed=11, start=initial, start_t=12)
        torch.testing.assert_close(states[12][0], states[12][1], atol=0, rtol=0)
        self.assertFalse(torch.equal(output[0], output[1]))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue((output.abs() <= 1.00001).all())

    def test_paired_shapes_and_independent_splits(self):
        a, ya = make_shapes(40, 12, seed=1)
        b, yb = make_shapes(40, 12, seed=2)
        self.assertEqual(a.shape, (40, 144))
        self.assertEqual(int(ya.sum()), 20)
        self.assertEqual(int(yb.sum()), 20)
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(len({row.tobytes() for row in a}), len(a))
        self.assertFalse({row.tobytes() for row in a} & {row.tobytes() for row in b})

    def test_shape_judges_resist_background_only_noise(self):
        train, ytrain = make_shapes(1600, 12, 42)
        valid, yvalid = make_shapes(400, 12, 43)
        test, ytest = make_shapes(400, 12, 44)
        models = fit_image_evaluators(train, ytrain, valid, yvalid)
        audit = background_check(models, train, test, ytest, test, 42)
        self.assertGreater(audit["background_pixels"], 60)
        for metrics in audit["metrics"].values():
            self.assertGreater(metrics["clean_accuracy"], .97)
            self.assertGreater(metrics["background_noise_accuracy"], .97)
            self.assertLess(metrics["background_flip_fraction"], .03)

    def test_rejected_checkpoint_reuse_preserves_existing_outputs(self):
        source = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="ddpm_reuse_test_") as name:
            root = Path(name)
            for script in ("diffusion.py", "run_demo.py", "shape_data.py", "shape_scores.py", "tsne_projection.py"):
                shutil.copy2(source / script, root / script)
            out = root / "results"
            out.mkdir()
            config = {"side": 12, "width": 256, "diffusion_steps": 64,
                      "train_steps": 20000, "seed": 42, "train_images": 1600,
                      "validation_images": 400, "test_images": 400}
            torch.save({"config": config}, out / "checkpoint.pt")
            sentinels = {"dataset.npz": b"existing dataset", "00_dataset.png": b"existing image",
                         "summary.json": b'{"existing": true}'}
            for file, content in sentinels.items():
                (out / file).write_bytes(content)
            process = subprocess.run(
                [sys.executable, str(root / "run_demo.py"), "--reuse", "--seed", "999"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("config differs", process.stderr)
            for file, content in sentinels.items():
                self.assertEqual((out / file).read_bytes(), content)

    def test_rejected_rescore_preserves_existing_outputs(self):
        from run_demo import MANIFEST, publish_scores
        source = Path(__file__).resolve().parent / "results"
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            shutil.copyfile(source / MANIFEST, run / MANIFEST)
            summary = json.loads((source / "summary.json").read_text())
            summary["config"]["data_seed"] = 999
            (run / "summary.json").write_text("original")
            with self.assertRaisesRegex(ValueError, "archived split"):
                publish_scores(summary, run)
            self.assertEqual((run / "summary.json").read_text(), "original")

    def test_checkpoint_source_compatibility(self):
        from run_demo import source_hashes, training_sources_compatible
        current = source_hashes()
        self.assertTrue(training_sources_compatible(current.copy(), current))
        self.assertFalse(training_sources_compatible({**current, "shape_data.py": "0" * 64}, current))
        for runner in (
            "ce9e47c0b8517a35c15d7fe4e6e8a1091b4723faba4f8e44b4527858890e2128",
            "c1a1a03d440a6a516436b5460aeb051d0793ba737799bd4dd1c811e0418c2150",
            "0738f557b55b06d7510d6a96345892b316f427acb383a5cbb2770106e94ca7d7",
            "f6447f9e5726c7774d71e3caa09ed7278c77b824ebf87177f82710372d485fa0",
        ):
            with self.subTest(runner=runner):
                stored = {"diffusion.py": current["diffusion.py"], "run_demo.py": runner}
                self.assertTrue(training_sources_compatible(stored, current))
                self.assertFalse(training_sources_compatible({**stored, "diffusion.py": "0" * 64}, current))
                self.assertFalse(training_sources_compatible(stored, {**current, "diffusion.py": "0" * 64}))
                self.assertFalse(training_sources_compatible(stored, {**current, "shape_data.py": "0" * 64}))
        for stored in (None, {}, {**current, "run_demo.py": "0" * 64}):
            self.assertFalse(training_sources_compatible(stored, current))


if __name__ == "__main__":
    unittest.main()
