"""Plot the transfer matrix and class-count diagnostic, without rerunning the U-Net."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from cross_time import HERE, LAYERS, REF, STEPS, save

plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"],
                     "text.color": "#15334a", "axes.labelcolor": "#385365",
                     "xtick.color": "#385365", "ytick.color": "#385365",
                     "font.size": 11, "axes.unicode_minus": False, "pdf.fonttype": 42})
CATS = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
C = ["#ce562d", "#007e78", "#264d7a"]


def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6)


def plot():
    with (HERE / "cross_time.csv").open() as f:
        rows = {(r["layer"], int(r["train_t"]), int(r["test_t"])): r for r in csv.DictReader(f)}
    assert len(rows) == 75
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    fig.text(.055, .942, "同一套分类规则，能跨噪声水平使用吗？", fontsize=22, weight="bold")
    fig.text(.943, .949, "CIFAR-10    /    DDPM", fontsize=12, weight="bold", ha="right", color=C[1])
    fig.text(.055, .897, "每行固定训练时的 PCA、标准化参数与线性分类器。每列使用同一批 2,000 张测试图像，前向时间步 t 越大，噪声越强。", color="#426072")
    cmap = LinearSegmentedColormap.from_list("ice", ["#f2f6fa", "#c2e9e1", "#65b3af", "#12697c", "#113553"])
    for i, (layer, title) in enumerate(LAYERS.items()):
        ax = fig.add_axes([.091 + i * .303, .568, .251, .25])
        values = np.array([[float(rows[layer, a, b]["accuracy"]) * 100 for b in STEPS] for a in STEPS])
        ax.imshow(values, vmin=5, vmax=81, cmap=cmap, aspect="auto")
        ax.set_xticks(range(5), STEPS)
        ax.set_yticks(range(5), STEPS)
        if i == 0:
            ax.set_ylabel("训练时间步", labelpad=6)
        ax.set_xlabel("测试时间步", labelpad=5)
        ax.set_title(title + "   /   准确率（%）", fontsize=13, pad=12)
        clean(ax)
        for (a, b), v in np.ndenumerate(values):
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=10.6,
                    color="white" if v >= 50 else "#15334a", weight="bold" if a == b else "normal")
    fig.text(.055, .435, "上采样层   /   固定 t = 100 的分类器", weight="bold", fontsize=14)
    fig.text(.54, .435, "测试 t = 0   /   每类被预测了多少次？", weight="bold", fontsize=14)
    ax = fig.add_axes([.092, .167, .35, .213])
    line_data = [[float(rows["up", REF, t][k]) * 100 for t in STEPS] for k in ("accuracy", "recentered_accuracy")]
    line_data.append([float(rows["up", t, t]["accuracy"]) * 100 for t in STEPS])
    labels = ["直接迁移", "校正均值", "各时间步重训"]
    ax.axhline(10, ls=":", color="#8295a1", zorder=1)
    for i in [2, 1, 0]:
        ax.plot(STEPS, line_data[i], ["o-", "s--", "^:"][i], color=C[i], ms=5+i, lw=2, label=labels[i])
    ax.set(ylim=(0, 90), yticks=[10, 30, 50, 70, 90], xticks=STEPS, ylabel="准确率（%）", xlabel="测试时间步")
    clean(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ee")
    with np.load(HERE / "cross_predictions.npz") as p:
        y = p["y"]
        pred = [p[f"up_{REF}_0"], p["up_0_centered"], p["up_0_0"]]
    counts = [np.bincount(v, minlength=10) for v in pred]
    assert all(row.sum() == len(y) for row in counts)
    save("class_counts.csv", [dict(label=k, name=s, actual=int((y == k).sum()),
         frozen=counts[0][k], recentered=counts[1][k], refit=counts[2][k]) for k, s in enumerate(CATS)])
    ax2 = fig.add_axes([.574, .167, .375, .213])
    ax2.axhline(200, ls="--", color="#8295a1", lw=1)
    for i, count in enumerate(counts):
        ax2.bar(np.arange(10) + (i - 1) * .26, count, width=.24, color=C[i])
    ax2.set(xticks=np.arange(10), xticklabels=CATS, ylabel="预测数量（张）", ylim=(0, 435), yticks=[0, 100, 200, 300, 400])
    for i in [3, 5, 8]:
        ax2.text(i - .26, counts[0][i] + 10, str(counts[0][i]), color=C[0], ha="center", fontsize=9.5)
    clean(ax2)
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", color="#e0e8ee")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], names[::-1], loc="center", bbox_to_anchor=(.5, .078), ncol=3, frameon=False, columnspacing=3)
    fig.text(.055, .025, "对角线为同时间步训练和测试。校正均值只用目标时间步的 4,000 张无标签训练图。左下虚线为随机水平 10%，右下虚线为每类真实数量 200 张。", fontsize=10, color="#426072")
    fig.savefig(HERE / "cross_time.png", dpi=145)
    fig.savefig(HERE / "cross_time.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plot()
