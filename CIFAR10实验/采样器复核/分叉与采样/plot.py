"""Quality of the three samplers and branch agreement under fixed_small."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":["Arial","Hiragino Sans GB","DejaVu Sans"],"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"text.color":"#254058"})
COLORS=["#ae6a44","#18776f","#485e93"]
NAMES=["旧 CNN","HOG-SVM","ResNet-56"]
MODELS=["legacy_cnn","hog_svm","resnet56"]


def rows(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def main():
    cond=("large50","small50","native1000")
    fmt=("50 步 · large","50 步 · small","1,000 步 · large")
    q={r["group"]:r for r in rows("samplers.csv")}
    fig=plt.figure(figsize=(12,7.8))
    fig.text(.06,.946,"同一噪声起点下，跳步方差改变终图的纹理与自动分类",fontsize=19,weight="bold")
    fig.text(.06,.899,"每列共享同一根编号。上下两种 50 步设置还共享逐步创新；原生 1,000 步沿不同时间网格采样。",fontsize=11)
    for i,(k,name) in enumerate(zip(cond,fmt)):
        with np.load(HERE/(k+".npz")) as f:
            pics=f["final"][:8].transpose(0,2,3,1)
        fig.text(.06,.788-i*.142,name,weight="bold")
        for j,img in enumerate(pics):
            ax=fig.add_axes([.23+j*.09,.732-i*.142,.08,.124])
            ax.imshow(np.clip(img/2+.5,0,1),interpolation="nearest"); ax.axis("off")
    cats=["real",*cond]
    show=["真实测试集","50 步 large","50 步 small","1,000 步 large"]
    ax=fig.add_axes([.11,.12,.34,.23])
    ax.bar(show,[float(q[k]["mean_abs"]) for k in cats],color=["#777f84",*COLORS])
    ax.set_ylabel("邻像素绝对差（横纵均值）")
    ax=fig.add_axes([.60,.12,.34,.23])
    for name,method,color in zip(NAMES,MODELS,COLORS):
        ax.plot(show,[float(q[k]["frog_"+method])*100 for k in cats],"o-",label=name,color=color)
    ax.set_ylabel("判为蛙（%）");ax.legend(loc="upper right",fontsize=8)
    fig.text(.06,.042,"展示预先指定的前 8 个起点。真实测试有 2,000 张，生成每组 64 张。模型判定缺少生成人工真值。",fontsize=10)
    fig.savefig(HERE/"采样器对照.png",dpi=150); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10.3,4.7))
    fig.subplots_adjust(left=.09,right=.97,bottom=.20,top=.77,wspace=.36)
    table=rows("branching.csv")
    for name,method,color in zip(NAMES,MODELS,COLORS):
        r=[p for p in table if p["setting"]=="small50" and p["method"]==method]
        xs=np.arange(4)
        for ax,key in zip(axs,("agreement","excess")):
            vals=np.array([float(v[key])*100 for v in r])
            ax.plot(xs,vals,"o-",color=color,label=name)
            if key=="excess":
                ax.fill_between(xs,[float(v["excess_lo"])*100 for v in r],
                                [float(v["excess_hi"])*100 for v in r],alpha=.12,color=color)
    for ax,title in zip(axs,("分支同类率（%）","减去实际类别机会率（百分点）")):
        ax.set(xticks=np.arange(4),xticklabels=["800","480","200","60"],xlabel="分叉时刻 t",ylabel=title)
        ax.axhline(0,color="#aaa",lw=.7);ax.grid(axis="y",alpha=.18)
    axs[0].legend(loc="upper left",fontsize=9)
    fig.suptitle("修正 50 步方差后，按原始轨迹估计分支稳定性",weight="bold",fontsize=16)
    fig.text(.07,.04,"64 根 × 每时刻 4 支。阴影为按根配对重采样的逐时刻 95% 区间。",fontsize=10)
    fig.savefig(HERE/"修正分叉.png",dpi=150);plt.close(fig)


if __name__=="__main__":
    main()
