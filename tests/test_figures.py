"""Compare the plotted marks with the archived data, without loading a model."""

import csv
from pathlib import Path
import sys
import unittest

import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 可视化 import draw


def agreement_percent(xy, labels):
    """Recompute the 15-neighbour fraction in blocks, excluding only the query row."""
    count = 0
    for start in range(0, len(xy), 100):
        rows = np.arange(start, min(start + 100, len(xy)))
        distances = ((xy[rows, None] - xy) ** 2).sum(axis=-1)
        distances[np.arange(len(rows)), rows] = np.inf
        nearest = np.argpartition(distances, 14, axis=1)[:, :15]
        count += np.count_nonzero(labels[nearest] == labels[rows, None])
    return 100 * count / (15 * len(xy))


class FigureTests(unittest.TestCase):
    def test_published_figure_set(self):
        gallery = draw.HERE / "图集"
        self.assertEqual({p.stem for p in gallery.glob("*.png")},
                         {stem for stem, _ in draw.FIGURES.values()})

    def make(self, name):
        fig = draw.FIGURES[name][1]()
        self.addCleanup(plt.close, fig)
        return fig

    def test_shared_scales_and_counts(self):
        for name in ("pca", "umap"):
            with self.subTest(method=name):
                left, right = self.make(name).axes
                self.assertEqual(left.get_xlim(), right.get_xlim())
                self.assertEqual(left.get_ylim(), right.get_ylim())
                for panel in (left, right):
                    self.assertEqual(sum(len(c.get_offsets()) for c in panel.collections), 2000)

    def test_independent_panels_report_two_dimensional_neighbors(self):
        fig = self.make("compare")
        root = draw.projection.APPENDIX
        with (root / "投影指标.csv").open(encoding="utf-8-sig", newline="") as f:
            table = {r["特征"]: r for r in csv.DictReader(f)}
        with np.load(root / "投影坐标.npz", allow_pickle=False) as data:
            for row, method in enumerate(("t-SNE", "UMAP")):
                for col, t in enumerate((100, 300, 900)):
                    ax = fig.axes[3 * row + col]
                    coords = data[f"{('tsne', 'umap')[row]}_2_up_{t}"].astype(float)
                    rate = agreement_percent(coords, data["y"])
                    self.assertAlmostEqual(rate, float(table[f"up_{t}"][f"{method}二维同类近邻占比(%)"]), places=5)
                    self.assertIn(f"{rate:.2f}%", ax.get_xlabel())
                    self.assertEqual(len(ax.collections[0].get_offsets()), 2000)

    def test_heatmap_and_readout(self):
        linear, mlp, _ = self.make("heatmap").axes
        for panel in (linear, mlp):
            self.assertEqual(panel.images[0].get_clim(), (0, 100))
        self.assertAlmostEqual(linear.images[0].get_array()[3, 1], 80.60)
        self.assertAlmostEqual(mlp.images[0].get_array()[3, 1], 80.20)
        self.assertEqual([t.get_text() for t in self.make("readout").axes[0].texts],
                         ["80.20%", "60.95%", "40.45%"])

    def test_paired_comparisons(self):
        branch = self.make("branching")
        self.assertTrue(branch.axes[0].xaxis_inverted())
        self.assertTrue(any("70.09" in t.get_text() for t in branch.texts))
        edits = self.make("intervention")
        intervals = [c.get_segments()[0][:, 0] for c in edits.axes[0].collections]
        self.assertEqual([lo <= 0 <= hi for lo, hi in intervals], [True, False, True, True])


if __name__ == "__main__":
    unittest.main()
