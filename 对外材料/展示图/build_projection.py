"""Redraw two archived forward-time projections using the local SciPilot figure skill."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "scipilot-mpl-cache"))

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "CIFAR10实验" / "笔记改进" / "共享坐标"
SKILL = Path(os.environ.get("SCIPILOT_FIGURE_SKILL", Path.home() / ".codex/skills/scipilot-figure-skill")).expanduser()
sys.path.insert(0, str(SKILL / "scripts"))
from export_figure import export_figure
from profile_data import profile_data
from setup_style import setup_style
from visual_qa import audit_layout

SIZE = (9, 5.6)
TIMES = (100, 900)
NAME = "01_类别特征的共享投影"
INK, MUTED, LIGHT = "#182A38", "#445E70", "#DDE5EB"
BLUE, ORANGE, GRAY = "#0072B2", "#AD4B18", "#8899A5"


def read_archive():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    with np.load(ARCHIVE / "coordinates.npz", allow_pickle=False) as archive:
        xy = archive["umap_xy"]
        digest = hashlib.sha256(np.ascontiguousarray(xy).tobytes()).hexdigest()
        if digest != manifest["coordinate_array_sha256"]["umap_xy"]:
            raise ValueError("UMAP array differs from the archived fingerprint")
        labels = archive["y"]
        np.testing.assert_array_equal(np.bincount(labels), np.full(10, 200))
        if np.unique(archive["ids"]).size != len(labels):
            raise ValueError("Test image IDs must be unique")
        times = archive["times"].tolist()
        raw = [xy[0, times.index(t)] for t in TIMES]
    with (ARCHIVE / "geometry.csv").open() as handle:
        rates = {int(r["t"]): float(r["original_agreement15"]) for r in csv.DictReader(handle)}
    return raw, labels, rates


def plot(out):
    raw, labels, rates = read_archive()
    frame = pd.DataFrame({
        "time": np.repeat(TIMES, len(labels)).astype(str),
        "class": np.tile(labels, len(TIMES)).astype(str),
        "x": np.concatenate(raw)[:, 0],
        "y": np.concatenate(raw)[:, 1],
    })
    profile = profile_data(frame, group_cols=["time", "class"])
    if profile["n_rows"] != 4000 or not np.isfinite(frame[["x", "y"]]).all().all():
        raise ValueError("Unexpected coordinates in the selected facets")

    setup_style(journal="general", lang="zh", constrained_layout=False)
    plt.style.use(str(SKILL / "styles/codex-research.mplstyle"))
    headings = {}
    if "Hiragino Sans GB W6" in font_manager.get_font_names():
        headings = {"fontfamily": "Hiragino Sans GB W6", "fontweight": "bold"}
    plt.rcParams.update({
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": LIGHT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .8,
        "font.size": 10, "svg.hashsalt": "cifar-shared-umap",
    })
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.965, bottom=.272, top=.762, wspace=.16)
    fig.text(.055, .918, "同一批图像在不同噪声下的特征投影", fontsize=19, **headings)
    fig.text(.055, .853, "CIFAR-10  ·  2,000 张测试图  ·  上采样层  ·  共享 UMAP 坐标", fontsize=11, color=MUTED)

    groups = [
        ("其他八类", (labels != 0) & (labels != 8), ".", GRAY, 9, .48),
        ("飞机", labels == 0, "o", BLUE, 12, .8),
        ("船", labels == 8, "^", ORANGE, 16, .77),
    ]
    # Draw the eight context classes first, then alternate the two focal classes
    # in small batches to limit draw-order bias where their projected points overlap.
    for i, (ax, coords, t, title) in enumerate(zip(axes, raw, TIMES, ("参考时间步", "高噪声时间步"))):
        ax.set_aspect("equal")
        ax.set_xlim(-10.5, 16.8)
        ax.set_ylim(-3.2, 15.1)
        ax.set_xticks([-10, -5, 0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        ax.grid(True, which="major", color=LIGHT, linewidth=.55, alpha=.85)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_title(f"t = {t}    {title}", fontsize=12, color=INK, loc="left", pad=8, **headings)
        ax.set_xlabel("UMAP 1", labelpad=5)
        if i == 0:
            ax.set_ylabel("UMAP 2", labelpad=5)
        _, mask, marker, color, size, alpha = groups[0]
        ax.scatter(*coords[mask].T, s=size, c=color, marker=marker, alpha=alpha, linewidths=0)
        batches = [np.array_split(np.flatnonzero(g[1]), 10) for g in groups[1:]]
        for batch in range(10):
            for g in ((0, 1) if batch % 2 == 0 else (1, 0)):
                _, _, marker, color, size, alpha = groups[g + 1]
                ax.scatter(*coords[batches[g][batch]].T, s=size, c=color, marker=marker,
                           alpha=alpha, linewidths=0)
        x = .09 if i == 0 else .559
        fig.text(x, .174, f"{rates[t]:.2%}", fontsize=17, color=INK, **headings)
        fig.text(x + .122, .178, "同类近邻率", fontsize=12, color=MUTED)

    legend = [Line2D([], [], ls="", marker=g[2], color=g[3], markersize=7, label=g[0])
              for g in (groups[1], groups[2], groups[0])]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.965, .865),
               ncol=3, columnspacing=.9, handlelength=.7, handletextpad=.4, fontsize=10)
    fig.add_artist(Line2D([.055, .965], [.13, .13], transform=fig.transFigure, color=LIGHT, lw=.8))
    fig.text(.055, .084, "每个点代表一张图。两个面板共用由训练集拟合的映射，每个时间步都保留全部十类。", fontsize=9, color=MUTED)
    fig.text(.055, .039, "同类近邻率在 1,024 维原生特征中计算，每图取 15 个近邻并排除自身。随机参照为 199 / 1,999 ≈ 9.95%。", fontsize=9, color=MUTED)
    issues = audit_layout(fig)
    if issues:
        raise RuntimeError(f"SciPilot layout audit: {issues}")
    export_figure(fig, str(out / NAME), formats=["pdf", "svg", "png"], dpi=360,
                  size_inches=SIZE, tight=False)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    plot(parser.parse_args().out)
