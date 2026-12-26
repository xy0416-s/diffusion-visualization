"""Offline checks for the published results. Requires only the Python standard library."""

import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "演示/演示数据"
EXPERIMENTS = ROOT / "实验"
SUPPLEMENT = EXPERIMENTS / "CIFAR10实验/方法学补试"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ArchiveTests(unittest.TestCase):
    def test_demo_sources_and_copies(self):
        records = read_json(DEMO / "来源清单.json")
        expected = {p.relative_to(DEMO).as_posix() for p in DEMO.rglob("*")
                    if p.suffix in {".csv", ".npz", ".json"} and p.name != "来源清单.json"}
        self.assertCountEqual([item["path"] for item in records], expected)
        for item in records:
            with self.subTest(path=item["path"]):
                self.assertEqual(digest(EXPERIMENTS / item["path"]), item["source_sha256"])
                self.assertEqual(digest(DEMO / item["path"]), item["demo_sha256"])

    def test_cifar_accuracy_from_predictions(self):
        folder = SUPPLEMENT / "CIFAR第二检查点"
        metrics = read_json(folder / "metrics.json")
        with (folder / "per_image.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), metrics["n_test"])
        self.assertEqual(len({row["image_id"] for row in rows}), len(rows))
        self.assertEqual(len(metrics["accuracy"]), 6)
        for model, expected in metrics["accuracy"].items():
            with self.subTest(model=model):
                correct = sum(row[model] == row["true_class"] for row in rows)
                self.assertAlmostEqual(correct / len(rows), expected)

    def test_recorded_logs(self):
        folder = SUPPLEMENT / "核验记录/run"
        checks = read_json(folder / "run.json")["checks"]
        self.assertCountEqual([item["name"] for item in checks], [p.stem for p in folder.glob("*.log")])
        for item in checks:
            with self.subTest(check=item["name"]):
                self.assertEqual(read_json(folder / (item["name"] + ".json")), item)
                self.assertEqual(digest(folder / (item["name"] + ".log")), item["log_sha256"])


if __name__ == "__main__":
    unittest.main()
