"""Draw shared training-fitted maps and separately fitted test-set projections."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "实验/CIFAR10实验/笔记改进/共享坐标"
APPENDIX = ROOT / "文档/研究报告/源稿/插图/特征投影"
INK, MUTED, LIGHT = "#182A38", "#445E70", "#DDE5EB"
CLASSES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")
COLORS = ("#0072B2", "#D48C00", "#5EAB9C", "#A64985", "#8B64C2",
          "#91603B", "#009674", "#D85562", "#D55E00", "#55647E")


def read_shared(key, times):
    manifest = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
    with np.load(ARCHIVE / "coordinates.npz", allow_pickle=False) as archive:
        values = archive[key]
        digest = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
        if digest != manifest["coordinate_array_sha256"][key]:
            raise ValueError(f"Archived coordinate fingerprint differs: {key}")
        # Row 0 is the unaligned activation. Row 1 uses time-specific mean alignment.
        steps = archive["times"].tolist()
        coords = np.stack([values[0, steps.index(t), :, :2] for t in times])
        ids, labels = archive["ids"], archive["y"]
    np.testing.assert_array_equal(np.bincount(labels), np.full(10, 200))
    if np.unique(ids).size != len(labels) or not np.isfinite(coords).all():
        raise ValueError("Invalid test IDs or coordinates")
    with (ARCHIVE / "geometry.csv").open(encoding="utf-8", newline="") as handle:
        rates = {int(r["t"]): float(r["original_agreement15"]) for r in csv.DictReader(handle)}
    return coords, labels, rates


def shared_umap():
    return shared("UMAP", "umap_xy")


def shared_pca():
    return shared("PCA", "pc64")


def shared(method, key):
    times = (100, 900)
    raw, labels, rates = read_shared(key, times)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.965, bottom=.272, top=.762, wspace=.16)
    fig.text(.055, .915, "同一批图像在不同噪声下的特征投影", fontsize=19, weight="bold")
    fig.text(.055, .85, f"CIFAR-10  ·  2,000 张测试图  ·  上采样层  ·  共享 {method} 坐标",
             fontsize=11, color=MUTED)

    groups = [
        ("其他八类", (labels != 0) & (labels != 8), ".", "#8899A5", 9, .48),
        ("飞机", labels == 0, "o", COLORS[0], 12, .8),
        ("船", labels == 8, "^", COLORS[8], 16, .77),
    ]
    # Alternate the foreground class in small batches to reduce overplotting bias.
    order = np.random.default_rng(42).permutation(len(labels))
    focal = [np.array_split(order[mask[order]], 10) for _, mask, *_ in groups[1:]]
    for i, (ax, coords, t) in enumerate(zip(axes, raw, times)):
        ax.set_aspect("equal", adjustable="box")
        ax.margins(.05)
        ax.grid(color=LIGHT, linewidth=.55, alpha=.85)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(LIGHT)
        ax.tick_params(length=0, pad=4, labelsize=9)
        ax.set_title(f"t = {t}", fontsize=12, loc="left", pad=7, weight="bold")
        ax.set_xlabel(f"{method} 1", labelpad=4)
        if i == 0:
            ax.set_ylabel(f"{method} 2", labelpad=5)
        _, mask, marker, color, size, alpha = groups[0]
        ax.scatter(*coords[mask].T, s=size, c=color, marker=marker, alpha=alpha, linewidths=0)
        for batch in range(10):
            for g in ((0, 1) if batch % 2 == 0 else (1, 0)):
                _, _, marker, color, size, alpha = groups[g + 1]
                ax.scatter(*coords[focal[g][batch]].T, s=size, c=color, marker=marker,
                           alpha=alpha, linewidths=0)
        x = .09 if i == 0 else .559
        fig.text(x, .17, f"{rates[t]:.2%}", fontsize=16, weight="bold")
        fig.text(x + .125, .175, "原始特征同类近邻率", fontsize=11, color=MUTED)

    legend = [Line2D([], [], ls="", marker=g[2], color=g[3], markersize=7, label=g[0])
              for g in (groups[1], groups[2], groups[0])]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.965, .865),
               ncol=3, columnspacing=.9, handlelength=.7, handletextpad=.4, fontsize=10)
    fig.add_artist(Line2D([.055, .965], [.13, .13], transform=fig.transFigure, color=LIGHT, lw=.8))
    fig.text(.055, .084, "每个点代表一张图。两个面板共用由训练集拟合的映射，每个时间步都保留全部十类。", fontsize=9, color=MUTED)
    fig.text(.055, .039, "同类近邻率在 1,024 维原生特征中计算，每图取 15 个近邻并排除自身。随机参照约为 9.95%。", fontsize=9, color=MUTED)
    return fig


def compare():
    """Show independent 2D embeddings, with a common colour and drawing order."""
    times = (100, 300, 900)
    methods = (("tsne", "t-SNE"), ("umap", "UMAP"))
    with np.load(APPENDIX / "投影坐标.npz", allow_pickle=False) as data:
        labels = data["y"]
        xy = {(key, t): data[f"{key}_2_up_{t}"] for key, _ in methods for t in times}
        with np.load(ARCHIVE / "coordinates.npz", allow_pickle=False) as shared_data:
            for field in ("ids", "y"):
                np.testing.assert_array_equal(data[field], shared_data[field])
    with (APPENDIX / "投影指标.csv").open(encoding="utf-8-sig", newline="") as handle:
        metrics = {r["特征"]: r for r in csv.DictReader(handle)}

    fig, axes = plt.subplots(2, 3, figsize=(10, 7.6))
    fig.subplots_adjust(left=.107, right=.976, top=.812, bottom=.118, wspace=.065, hspace=.23)
    fig.text(.037, .934, "噪声增强时，十类图像的特征怎样混合？", fontsize=18, weight="bold")
    fig.text(.963, .937, "CIFAR-10   /   上采样层", fontsize=11, ha="right", color=MUTED)
    handles = [Line2D([], [], ls="", marker="o", markersize=7, color=c, label=name)
               for c, name in zip(COLORS, CLASSES)]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.509, .882), ncol=10,
               columnspacing=1.4, handlelength=.75, handletextpad=.45, fontsize=10)
    order = np.random.default_rng(42).permutation(len(labels))
    colors = np.asarray(COLORS)[labels[order]]
    for row, (key, method) in enumerate(methods):
        for col, t in enumerate(times):
            ax = axes[row, col]
            points = xy[key, t]
            if points.shape != (2000, 2) or not np.isfinite(points).all():
                raise ValueError(f"Invalid projection: {key} / {t}")
            ax.scatter(*points[order].T, s=6, c=colors, linewidths=0, alpha=.76)
            ax.set_aspect("equal", adjustable="datalim")
            ax.margins(.04)
            ax.set(xticks=[], yticks=[], facecolor="#F6F8FA")
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"t = {t}", fontsize=12, weight="bold", pad=6)
            if col == 0:
                ax.set_ylabel(method, rotation=0, ha="right", va="center",
                              fontsize=12, weight="bold", labelpad=9)
            rate = float(metrics[f"up_{t}"][f"{method}二维同类近邻占比(%)"])
            ax.set_xlabel(f"二维同类近邻率   {rate:.2f}%", labelpad=6)
    fig.text(.037, .025, "每格使用同一批 2,000 张测试图，单独拟合。颜色表示真实类别。近邻率按二维坐标计算，取 15 个近邻并排除自身。",
             color=MUTED, fontsize=9.5)
    return fig
