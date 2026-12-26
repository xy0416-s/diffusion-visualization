"""Compare two pairs of archived classifiers on the same labeled test images."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def paired_recall(truth, before, after, comparison):
    if truth.shape != before.shape or before.shape != after.shape or truth.ndim != 1:
        raise ValueError("Expected one prediction per test image in each condition")
    for labels in (truth, before, after):
        if not np.isin(labels, np.arange(len(CLASSES))).all():
            raise ValueError("Unknown CIFAR-10 label")
    for i, name in enumerate(CLASSES):
        mask = truth == i
        n = int(mask.sum())
        if not n:
            raise ValueError(f"Missing class {name}")
        a = before[mask] == i
        b = after[mask] == i
        yield dict(comparison=comparison, class_name=name, n=n, correct_before=int(a.sum()),
                   correct_after=int(b.sum()), gained=int((~a & b).sum()), lost=int((a & ~b).sum()),
                   recall_before=float(a.mean()), recall_after=float(b.mean()),
                   delta_pp=round(100 * (int(b.sum()) - int(a.sum())) / n, 6))


def main():
    with (np.load(HERE.parent / "results" / "predictions.npz") as probes,
          np.load(HERE / "cross_predictions.npz") as cross):
        np.testing.assert_array_equal(probes["ids"], cross["ids"])
        np.testing.assert_array_equal(probes["y"], cross["y"])
        if len(np.unique(cross["ids"])) != len(cross["ids"]):
            raise ValueError("Duplicate test IDs")
        rows = list(paired_recall(probes["y"], probes["pixels_100"], probes["up_100"], "pixels_to_up_mlp_t100"))
        rows.extend(paired_recall(cross["y"], cross["up_100_0"], cross["up_0_centered"], "t100_to_t0_linear_mean_correction"))
    with (HERE / "class_recall.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
