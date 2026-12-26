"""Plot the predefined image examples and the paired occlusion contrasts."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from features import dataset

NAMES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": "#1d3448"})


def main():
    images, labels, ids = dataset()
    index = {image_id: i for i, image_id in enumerate(ids)}
    chance = json.loads((HERE/"chance.json").read_text())
    with (HERE/"metrics.csv").open() as f:
        rows = {r["region"]:r for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(12.4, 7.3))
    fig.text(.055, .955, "遮住上采样层最支持真实类别的位置，会改变分类分数吗？", fontsize=18, weight="bold")
    fig.text(.055, .91, "CIFAR-10  ·  t = 100  ·  400 张图 / 每类 40 张  ·  每张都测试全部 16 个等面积位置", color="#506874")
    with np.load(HERE/"scores.npz") as f:
        for c, cls in enumerate(NAMES):
            i = np.flatnonzero(f["y"] == c)[0]
            rr, cc = divmod(int(f["tile_contributions"][i].argmax()), 4)
            ax = fig.add_axes([.055 + .103*(c%5), .595-.257*(c//5), .091, .185])
            source = index[f["ids"][i]]
            np.testing.assert_equal(labels[source], c)
            img = images[source].numpy().transpose(1, 2, 0) * .5 + .5
            ax.imshow(img.clip(0, 1), interpolation="nearest")
            ax.add_patch(Rectangle((cc*8-.5, rr*8-.5), 8, 8, fill=False, lw=2.1, edgecolor="#ffbb4a"))
            ax.set(title=cls, xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
        y = f["y"]
        idx = np.arange(len(y))
        original = f["original"]
        masked = f["masked"]
        alt = f["rivals"]
        drops = (original[idx, y]-original[idx, alt])[:, None] - (masked[idx,:,y]-masked[idx,:,alt])
        high = drops[idx, f["tile_contributions"].argmax(1)] - drops.mean(1)
    ax = fig.add_axes([.67, .50, .27, .24])
    for i, (key, lab, col) in enumerate((("highest", "最高响应", "#06786e"), ("lowest", "最低响应", "#6977a1"))):
        r = rows[key]
        est, lo, hi = [float(r[v]) for v in ("delta_vs_uniform", "low95", "high95")]
        ax.plot([lo, hi], [i, i], lw=3, color=col)
        ax.plot(est, i, "o", color=col)
        ax.text(est, i-.17, f"{est:+.3f}", ha="center", va="bottom", fontsize=9)
    ax.set(yticks=[0, 1], yticklabels=["最高响应", "最低响应"], ylim=(1.6,-.65),
           xlabel="相对均匀随机位置的额外分差下降量")
    ax.axvline(0, ls="--", color="#789192", lw=1)
    ax.set_title("原图配对的均值与 95% 区间", fontsize=12)
    ax2 = fig.add_axes([.685, .22, .255, .155])
    ax2.hist(high, bins=30, color="#5fa59e", edgecolor="white", linewidth=.4)
    ax2.axvline(0, color="#445759", lw=1)
    ax2.set_xlabel("最高块减随机块，逐图差值", fontsize=9)
    ax2.set_ylabel("图数", fontsize=9)
    ax2.set_title(f"全部差值 · 均值 {chance['mean']:.3f} / 中位数 {chance['median']:.3f}", fontsize=10)
    hit = chance["maximum"]
    fig.text(.055, .22, "橙框为真实类别分差贡献最高的 8×8 块，每类展示固定的首张图。\n"
             f"最高响应块命中最敏感位置 {hit['observed']}/{hit['n_images']} 张，均匀随机选块期望 {hit['expected']:.0f} 张。", fontsize=11)
    fig.text(.055, .072, "用训练集 RGB 均值遮住输入，再用相同噪声完整运行冻结的 U-Net。无物体掩膜，框选位置仅表示读出敏感度。", color="#4c636f", fontsize=10)
    fig.savefig(HERE/"空间遮挡.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
