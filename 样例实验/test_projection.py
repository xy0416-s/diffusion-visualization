"""Exercise the published reference projections and the archive integrity checks."""

import json
from contextlib import redirect_stderr
import io
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from shape_data import dataset_sha256, load_splits
from tsne_projection import MANIFEST, OUTPUTS, sha256, verify


ROOT = Path(__file__).resolve().parent


class ArchiveChecks(unittest.TestCase):
    def test_published_outputs_and_regenerated_splits(self):
        for name in ("results", "pilot_run_3500"):
            with self.subTest(run=name):
                run = ROOT / name
                manifest = json.loads((run / MANIFEST).read_text())
                for filename in OUTPUTS:
                    self.assertEqual(sha256(run / filename), manifest["output_sha256"][filename])
                self.assertEqual(dataset_sha256(load_splits(run)), manifest["input_sha256"]["generated_splits"])

    @unittest.skipUnless((ROOT / "results/features.npz").is_file(), "需要重建主实验特征")
    def test_metadata_drift_passes_but_parameter_drift_fails(self):
        source = ROOT / "results"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for name in (*OUTPUTS, "features.npz", "summary.json"):
                (dest / name).symlink_to(source / name)
            stored = json.loads((source / MANIFEST).read_text())
            stored["runtime"]["os_release"] = "another recorded version"
            stored["script_sha256"] = "0" * 64
            (dest / MANIFEST).write_text(json.dumps(stored))
            with redirect_stderr(io.StringIO()) as output:
                verify(dest, 42)
            self.assertIn("runtime, script_sha256", output.getvalue())
            stored["tsne"]["perplexity"] = 31
            (dest / MANIFEST).write_text(json.dumps(stored))
            with self.assertRaisesRegex(ValueError, "Rebuilt manifest differs in tsne"):
                verify(dest, 42)

    def test_rebuild_both_published_runs(self):
        for name in ("results", "pilot_run_3500"):
            with self.subTest(run=name):
                run = ROOT / name
                if not (run / "features.npz").is_file():
                    self.skipTest(f"需要重建 {name}/features.npz")
                seed = json.loads((run / "summary.json").read_text())["config"]["seed"]
                verify(run, seed)

    def test_verify_checks_generated_inputs_without_saving_images(self):
        source = ROOT / "results"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for name in OUTPUTS:
                (dest / name).symlink_to(source / name)
            # The split check runs after the feature digest, before any feature is loaded.
            (dest / "features.npz").write_bytes(b"fixture")
            stored = json.loads((source / MANIFEST).read_text())
            stored["input_sha256"]["features.npz"] = sha256(dest / "features.npz")
            (dest / MANIFEST).write_text(json.dumps(stored))
            summary = json.loads((source / "summary.json").read_text())
            summary["config"]["seed"] += 1
            (dest / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "Reconstructed dataset SHA-256 differs"):
                verify(dest, 42)
            self.assertFalse((dest / "dataset.npz").exists())

    def test_refuses_tampered_coordinate_file(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for name in (*OUTPUTS, MANIFEST):
                shutil.copyfile(ROOT / "results" / name, dest / name)
            with (dest / "tsne_t0.npy").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Archived output SHA-256 differs: tsne_t0.npy"):
                verify(dest, 42)

    def test_refuses_swapped_feature_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            for name in (*OUTPUTS, MANIFEST):
                shutil.copyfile(ROOT / "results" / name, dest / name)
            (dest / "features.npz").write_bytes(b"wrong archive")
            with self.assertRaisesRegex(ValueError, "Archived input SHA-256 differs: features.npz"):
                verify(dest, 42)

    def test_reported_disagreement_counts_correspond_to_individual_images(self):
        for name in ("results", "pilot_run_3500"):
            with self.subTest(run=name):
                run = ROOT / name
                with np.load(run / "generated.npz") as raw:
                    a, b = raw["predicted_labels"], raw["knn_labels"]
                recorded = json.loads((run / "summary.json").read_text())["evaluation"]
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(recorded["n_generated"], len(a))
                self.assertEqual(recorded["generated_disagreement_count"], np.count_nonzero(a != b))


if __name__ == "__main__":
    unittest.main()
