"""Create the report figures from saved out-of-sample predictions and coordinates."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from features import OUT, LAYERS, TIMES, SEED, SIZES, dataset
from evaluate import MAIN

plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"],
                     "text.color": "#172e45", "axes.labelcolor": "#43596b",
                     "xtick.color": "#43596b", "ytick.color": "#43596b",
                     "font.size": 11, "axes.unicode_minus": False, "pdf.fonttype": 42})
CLASSES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
COLORS = np.array(["#2067bc", "#ed882d", "#2a9d65", "#d23e59", "#9062c1",
                   "#885032", "#db66ae", "#75828d", "#bcac11", "#009ca9"])
NAMES = ["AE", "VAE", "DDPM 中间层 · t = 100"]
STEPS = sorted(TIMES)
LAYER_NAMES = ["带噪像素", "下采样层", "中间层", "上采样层"]


def page(title, subtitle, n):
    fig = plt.figure(figsize=(13, 8))
    fig.text(.055, .941, title, fontsize=21, weight="bold", va="center")
    fig.text(.055, .886, subtitle, fontsize=11, color="#455c70")
    fig.text(.945, .94, f"CIFAR-10   /   {n:02d}", color="#14786e", ha="right", weight="bold")
    fig.add_artist(Line2D([.055, .945], [.858, .858], transform=fig.transFigure, color="#c5d3db"))
    return fig


def finish(fig, pdf, name, note):
    fig.text(.055, .041, note, fontsize=10, color="#455c70")
    fig.savefig(OUT / f"{name}.png", dpi=165)
    pdf.savefig(fig, dpi=160)
    plt.close(fig)


def legend(fig, y):
    keys = [Line2D([], [], marker="o", color=c, ms=7, lw=0) for c in COLORS]
    fig.legend(keys, CLASSES, ncol=10, loc="center", bbox_to_anchor=(.5, y),
               frameon=False, handletextpad=.2, columnspacing=1.65)


def heatmap(pdf, scores):
    fig = page("不同噪声水平下，哪一层最容易读出类别？",
               "同一批 2,000 张测试图像，每类 200 张。各表示统一为 64 维，每个格子独立训练分类器。", 1)
    cmap = LinearSegmentedColormap.from_list("sea", ["#f0f5f8", "#91d9cc", "#207f82", "#103955"])
    for k, (metric, label) in enumerate([("linear_acc", "线性分类器"), ("mlp_acc", "多层感知机（MLP）")]):
        ax = fig.add_axes([.113 + k*.46, .32, .361, .415])
        z = np.array([[float(scores[f"{layer}_{t}"][metric]) for t in STEPS] for layer in LAYERS])
        ax.imshow(z, cmap=cmap, vmin=.08, vmax=.8, aspect="auto")
        ax.set_xticks(range(len(STEPS)), STEPS)
        ax.set_yticks(range(4), LAYER_NAMES)
        ax.tick_params(length=0, pad=8)
        ax.set_xlabel("前向扩散时间步 t", labelpad=11)
        ax.set_title(label + "  /  测试准确率", pad=20, fontsize=14)
        for (i, j), value in np.ndenumerate(z):
            ax.text(j, i, f"{value*100:.2f}%", ha="center", va="center", fontsize=11,
                    color="white" if value > .49 else "#112f43", fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(.055, .151, "读图提示", color="#14786e", weight="bold", fontsize=12)
    fig.text(.15, .151, "从左至右噪声增强。颜色越深，类别越容易读出。均衡十分类的随机准确率为 10%。")
    finish(fig, pdf, "01_accuracy", "DDPM 权重冻结。训练集拟合 PCA 与标准化参数，验证集选取 MLP 轮次，测试集仅用于评估。")


def scatter(ax, points, y):
    kwargs = dict(s=7, alpha=.72, linewidths=0, c=COLORS[y], rasterized=True)
    if points.shape[1] == 3:
        ax.scatter(*points.T, depthshade=False, **kwargs)
        ax.view_init(elev=22, azim=-53)
        ax.set(xticks=[], yticks=[], zticks=[])
        ax.set_box_aspect((1, 1, .85), zoom=1.12)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("#f1f5f8")
            axis.line.set_color("#bdcbd4")
    else:
        ax.scatter(*points.T, **kwargs)
        ax.set(xticks=[], yticks=[], facecolor="#f8fafc")
        ax.set_aspect("equal", adjustable="datalim")
        for s in ax.spines.values():
            s.set_visible(False)


def comparison(pdf, coords, scores, method, label, n):
    fig = page(label + " 投影下的三种图像表示",
               "上排为三维投影，下排为二维投影。每个点对应一张测试图片，颜色表示真实类别。列标题给出 64 维特征的 MLP 准确率。", n)
    for j, (key, title) in enumerate(zip(MAIN, NAMES)):
        center = .195 + j * .305
        acc = float(scores[key]["mlp_acc"])
        fig.text(center, .807, f"{title}    {acc:.2%}", ha="center", weight="bold", fontsize=13)
        for d, bottom, height in [(3, .461, .335), (2, .143, .31)]:
            ax = fig.add_axes([center-.14, bottom, .28, height], projection="3d" if d == 3 else None)
            scatter(ax, coords[f"{method}_{d}_{key}"], coords["y"])
    legend(fig, .099)
    finish(fig, pdf, f"{n:02d}_{method}", "各图单独降维。AE、VAE 的 25 轮训练在最后一轮取得最低验证误差。DDPM 使用预训练权重，三者训练预算不同。")


def progression(pdf, coords, scores):
    import torch
    fig = page("从清晰图像到高噪声输入", "上排展示同一组测试图像的前向加噪结果，下排展示对应时间步的 DDPM 中间层 UMAP 投影。", 4)
    x, y, ids = dataset()
    np.testing.assert_array_equal(ids[-SIZES[2]:], coords["ids"])
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(SEED + 1))
    selected = [np.flatnonzero(coords["y"] == c)[0] + len(y) - SIZES[2] for c in (0, 1, 3, 8)]
    alpha = json.loads((OUT / "ddpm.json").read_text())
    for j, t in enumerate(STEPS):
        center = .14 + .18*j
        a = alpha[str(t)]["alpha_bar"]
        images = (np.sqrt(a)*x[selected].numpy() + np.sqrt(1-a)*noise[selected].numpy())
        grid = images.reshape(2, 2, 3, 32, 32).transpose(0, 3, 1, 4, 2).reshape(64, 64, 3)
        ax = fig.add_axes([center-.08, .553, .16, .236])
        ax.imshow(np.clip(grid*.5+.5, 0, 1), interpolation="nearest")
        ax.set_title(f"t = {t}", fontsize=13, weight="bold")
        ax.axis("off")
        ax = fig.add_axes([center-.085, .231, .17, .27])
        scatter(ax, coords[f"umap_2_mid_{t}"], coords["y"])
        acc = float(scores[f"mid_{t}"]["mlp_acc"])
        fig.text(center, .188, f"MLP   {acc:.2%}", ha="center", weight="bold")
    legend(fig, .109)
    finish(fig, pdf, "04_time", "各时间步复用同一张图的噪声方向，分别拟合 PCA、MLP 和 UMAP。投影坐标不能作为单张图片的移动轨迹。显示时将图像裁剪到有效色域。")


def channel_plot(pdf):
    with (OUT / "channel.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = page("模拟传输后，类别还能被读出多少？",
               "分类器在没有额外通信噪声的特征上训练，再对加入高斯信道噪声并量化的测试特征分类。每点为 5 次噪声重复的均值。", 5)
    colors = ["#2573b4", "#d8842d", "#14786e"]
    for j, bits in enumerate([4, 6, 8]):
        ax = fig.add_axes([.078 + .30*j, .256, .258, .495])
        for i, key in enumerate(MAIN):
            snrs = [0, 5, 10, 20]
            values = np.array([[float(row["accuracy"])*100 for row in rows
                                if row["name"] == key and int(row["bits"]) == bits
                                and int(row["snr_db"]) == snr] for snr in snrs])
            ax.errorbar(snrs, values.mean(1), yerr=values.std(1, ddof=1), label=NAMES[i],
                        color=colors[i], marker="os^"[i], lw=2, capsize=3)
        ax.axhline(10, color="#8799a5", ls="--", lw=1)
        ax.set(xticks=snrs, ylim=(0, 100), xlabel="通信信噪比（dB）")
        ax.set_title(f"{bits} bit 量化", pad=13)
        ax.grid(axis="y", color="#dfe8ee", lw=.8)
        for s in ax.spines.values():
            s.set_visible(False)
        if j == 0:
            ax.set_ylabel("类别推断准确率（%）")
            fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .14),
                       ncol=3, columnspacing=3, frameon=False)
    finish(fig, pdf, "05_channel", "误差棒表示噪声重复的样本标准差，虚线为随机水平。横轴是额外通信信道的信噪比。DDPM 时间步固定为 100。")


if __name__ == "__main__":
    with (OUT / "metrics.csv").open() as f:
        scores = {row["name"]: row for row in csv.DictReader(f)}
    coords = np.load(OUT / "projections.npz")
    with PdfPages(OUT / "CIFAR10_语义表示图集.pdf") as pdf:
        heatmap(pdf, scores)
        comparison(pdf, coords, scores, "tsne", "t-SNE", 2)
        comparison(pdf, coords, scores, "umap", "UMAP", 3)
        progression(pdf, coords, scores)
        channel_plot(pdf)
