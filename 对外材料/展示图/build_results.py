"""Rebuild the three quantitative CIFAR-10 presentation figures from archived results."""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "scipilot-cifar-mpl"))
SKILL = Path(os.environ.get("SCIPILOT_FIGURE_SKILL", "~/.codex/skills/scipilot-figure-skill")).expanduser()
sys.path.insert(0, str(SKILL / "scripts"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "CIFAR10实验"
SUP = DATA / "方法学补试"
SAMPLER = DATA / "采样器复核"
SIZE = (9, 5.6)
INK, MUTED, TEAL, OCHRE, GRID = "#182A38", "#435B67", "#007283", "#A24C21", "#D8E1E4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def emphasis():
    if "Hiragino Sans GB W6" in font_manager.get_font_names():
        return {"fontfamily": "Hiragino Sans GB W6", "weight": "bold"}
    return {}


def rule(fig, y):
    fig.add_artist(Line2D([.07, .95], [y, y], transform=fig.transFigure, color=GRID, lw=.75))


def canvas(tag, title, sub):
    fig = plt.figure(figsize=SIZE, layout="none")
    fig.text(.07, .936, tag, color=TEAL, fontsize=10, **emphasis())
    fig.text(.07, .834, title, color=INK, fontsize=21, **emphasis())
    fig.text(.07, .762, sub, color=MUTED, fontsize=11)
    rule(fig, .721)
    return fig


def caption(fig, line1, line2):
    rule(fig, .157)
    for y, label in [(.097, line1), (.048, line2)]:
        fig.text(.07, y, label, color=MUTED, fontsize=9.3)


def horizontal_grid(ax):
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=7, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.75, color=GRID)


def readout():
    src = read_json(SUP / "CIFAR第二检查点/metrics.json")
    a = src["accuracy"]
    scores = [100*a[k] for k in ("reference_mlp", "second_mlp", "pixels_mlp")]
    n = src["n_test"]
    delta, low, high = [100*v for v in src["contrast_estimate_and_95pct_image_bootstrap"]["second_minus_pixels_mlp"]]
    fig = canvas("02   /   CIFAR-10     类别读出", "两个模型的中间特征都能读出类别",
                 f"同一批 {n:,} 张测试图  ·  时间步 t = 100  ·  多层感知机探针")
    ax = fig.add_axes([.28, .304, .63, .345])
    horizontal_grid(ax)
    ax.set(xlim=(0, 100), ylim=(-.5, 2.5), xticks=range(0, 101, 20),
           yticks=[2, 1, 0], yticklabels=["原始 DDPM 特征", "第二个 DDPM 特征", "带噪像素"])
    ax.set_xlabel("测试集类别预测准确率（%）", labelpad=8)
    for y, score, color, marker in zip([2, 1, 0], scores, [TEAL, TEAL, MUTED], ["o","s","D"]):
        ax.plot([0,score], [y,y], color=color, alpha=.55, lw=2, solid_capstyle="round")
        ax.plot(score,y,marker=marker,color=color,ms=7.5)
        ax.annotate(f"{score:.2f}%", (score,y), xytext=(9,0), textcoords="offset points",
                    va="center", color=INK, **emphasis())
    caption(fig, f"第二个模型比带噪像素高 {delta:.2f} 个百分点（按图像配对的 95% 区间 {low:.2f} 至 {high:.2f}）。",
            "比较限于所测时间步及空间分辨率匹配的上采样层。两个模型的架构和训练设置不同。")
    return fig


def branching():
    rows = sorted((r for r in read_csv(SUP/"配对统计/branching.csv") if r["method"]=="resnet56"),
                  key=lambda r:int(r["t"]), reverse=True)
    if [int(r["t"]) for r in rows] != [800,480,200,60] or {int(r["roots"]) for r in rows}!={64}:
        raise ValueError("Unexpected branching design")
    late, = [r for r in read_csv(SUP/"配对统计/branch_contrast.csv") if r["method"]=="resnet56"]
    fig = canvas("03   /   CIFAR-10     反向分叉", "分叉越晚，同一轨迹的分支越常被判为同类",
                 "50 步 fixed_small 采样  ·  64 条轨迹，每条分为 4 支  ·  ResNet-56 判定类别")
    ax = fig.add_axes([.16,.31,.75,.36])
    ax.set(xlim=(860,0), ylim=(-10,90), xticks=[800,480,200,60], yticks=[0,20,40,60,80])
    ax.spines[["left","right","top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6, colors=MUTED)
    ax.grid(axis="y",color=GRID, lw=.7)
    ax.axhline(0,color=MUTED,lw=1,ls="--")
    ax.set_ylabel("超出机会水平的同类率\n（个百分点）",labelpad=8)
    ax.set_xlabel("分叉时间步 t（从去噪早期到晚期）",labelpad=9)
    for r in rows:
        t = int(r["t"])
        m, lo, hi = [100*float(r[k]) for k in ("excess","low95","high95")]
        ax.errorbar(t,m,yerr=[[m-lo],[hi-m]],fmt="o",color=TEAL,ms=7,capsize=4,elinewidth=2)
        ax.annotate(f"{m:.2f}",(t,hi),xytext=(0,6),textcoords="offset points",ha="center",
                    color=INK,**emphasis(),size=10)
    d, lo, hi = [100*float(late[k]) for k in ("cross_root_delta","low95","high95")]
    caption(fig,"每个点均扣除该时刻不同轨迹间的同类率。竖线为按原始轨迹重采样的 95% 区间。",
            f"t=60 相对 t=800 的配对差为 +{d:.2f} 个百分点（95% 区间 {lo:.2f} 至 {hi:.2f}）。仅观察了这四个时刻。")
    return fig


def contrasts():
    primal, = [r for r in read_csv(SAMPLER/"生成干预/contrasts.csv")
               if (r["evaluator"],r["metric"],float(r["dose"]),r["comparison"]) ==
               ("ResNet","ship_minus_plane",1.0,"candidate_minus_mean_random")]
    first = read_json(SAMPLER/"目标富集/metrics.json")
    repeat = read_json(SUP/"干预独立重复/metrics.json")["enriched_primary"]
    light = read_json(SUP/"无关属性方向/metrics.json")["primary_target_category_minus_brightness"]
    return [[float(primal[k]) for k in ("mean","low95","high95")],
            [first["contrast"], *first["ci95"]], [repeat["mean_paired_contrast"], *repeat["ci95"]],
            [light["mean"], *light["ci95"]]]


def intervention():
    fig = canvas("04   /   CIFAR-10     类别干预", "首次富集的正向结果未在独立重复中得到确认",
                 "飞机／船  ·  一倍剂量  ·  每行 64 条轨迹  ·  ResNet-56 评分")
    ax=fig.add_axes([.355,.325,.375,.317])
    horizontal_grid(ax)
    ax.set(xlim=(-.17,.37),ylim=(-.5,3.5),xticks=[-.1,0,.1,.2,.3],yticks=[])
    ax.axvline(0,color=INK,lw=1.15,ls=(0,(3,3)))
    ax.set_xlabel("类别方向相对对照的评分变化差",labelpad=8)
    fig.text(.07,.666,"样本  /  比较方向",fontsize=9,color=MUTED)
    fig.text(.754,.666,"平均差  [95% 区间]",fontsize=9,color=MUTED)
    labels = ["未筛选主检验  /  随机","首次富集（探索） /  随机","独立重复  /  随机","同批亮度对照  /  亮度"]
    for y, (m,lo,hi), label, shape in zip([3,2,1,0],contrasts(),labels,["o","D","s","^"]):
        color = OCHRE if y==2 else TEAL
        fy = .325 + .317 * (y+.5)/4
        fig.text(.07,fy,label,va="center",color=INK,fontsize=10.5)
        fig.text(.754,fy,f"{m:+.4f}  [{lo:+.4f}, {hi:+.4f}]",va="center",color=INK,fontsize=9.7)
        ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=shape,color=color,ms=7,capsize=4,elinewidth=2)
    caption(fig,"评分为 P(船) − P(飞机)。每条轨迹先计算正、负端点之差，再减去对照方向的端点差。",
            "前三行对照为三条等范数随机方向的均值。末两行使用同一批轨迹，配对 95% 区间均跨零。")
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--preview",action="store_true",help="write only 130 dpi PNG previews")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    setup_style(journal="general",lang="zh")
    plt.style.use(str(SKILL/"styles/codex-research.mplstyle"))
    plt.rcParams.update({"text.color":INK,"axes.labelcolor":INK,"figure.constrained_layout.use":False})
    for name, make in [("02_类别读出",readout),("03_反向分叉",branching),("04_类别干预",intervention)]:
        fig=make()
        issues=audit_layout(fig)
        if issues:
            raise ValueError(f"{name} layout audit: {issues}")
        if args.preview:
            fig.savefig(args.out/(name+"_preview.png"),dpi=130)
        else:
            export_figure(fig,str(args.out/name),formats=["pdf","svg","png"],dpi=360,tight=False)
        plt.close(fig)


if __name__=="__main__":
    main()
