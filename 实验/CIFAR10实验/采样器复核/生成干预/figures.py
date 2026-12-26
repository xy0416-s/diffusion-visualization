"""Dose response and matched examples for the corrected reverse sampler."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":["Arial","Hiragino Sans GB","Heiti SC","DejaVu Sans"],
                     "axes.unicode_minus":False,"font.size":10,"text.color":"#233f50"})


def read(folder, filename):
    with (folder/filename).open() as stream:
        return list(csv.DictReader(stream))


def draw(folder):
    contrasts=read(folder,"contrasts.csv")
    secondary=read(folder,"secondary.csv")
    ds=np.array([.5,1,2])
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.2),gridspec_kw={"width_ratios":[1.07,1]})
    for label,color,offset in (("ResNet","#1a7981",-.023),("old_CNN","#d28337",.023)):
        rows=[r for r in contrasts if r["evaluator"]==label and r["metric"]=="ship_minus_plane"
              and r["comparison"]=="candidate_minus_mean_random"]
        av,lo,hi=np.array([[float(r[k]) for r in rows] for k in ("mean","low95","high95")])
        axes[0].errorbar(ds+offset,av,yerr=[av-lo,hi-av],fmt="o-",color=color,label=label,capsize=4)
    axes[0].axhline(0,color="#8899a2",linestyle="--",linewidth=1.)
    axes[0].set(title="候选方向减去等范数随机对照",ylabel="船减飞机概率分差的配对端点变化",xlabel="剂量（1 倍为预设主比较）",xticks=ds)
    axes[0].legend(frameon=False)
    for n,c,style in (("ship_minus_plane","#1a7981","o-"),("random_871","#b6a598","x--"),
                      ("random_872","#8e8274","x--"),("random_873","#826749","x--")):
        rows=[r for r in secondary if r["direction"]==n and r["measure"]=="rms_plus_minus"]
        axes[1].plot(ds,[float(r["mean"]) for r in rows],style,color=c,label="候选方向" if n.startswith("ship") else n)
    axes[1].set(title="正负端点图像改变的幅度",ylabel="像素 RMS（像素以 [−1,1] 表示）",xlabel="剂量",xticks=ds)
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("提前窗口 t=480 至 200 · 64 条共享真实反向轨迹",fontweight="bold")
    fig.tight_layout()
    fig.savefig(folder/"剂量扫描.png",dpi=150)
    plt.close(fig)
    with np.load(folder/"outputs.npz") as im,np.load(folder/"scores.npz") as score:
        imgs,b=im["images"],im["baseline"]
        endpoint=score["ResNet"][0,1]
        gap=endpoint[1,:,8]-endpoint[1,:,0]-endpoint[0,:,8]+endpoint[0,:,0]
        ids=np.concatenate((np.arange(4),np.argsort(gap,kind="stable")[:4]))
        fig,aa=plt.subplots(5,8,figsize=(11.4,7))
        selected=[b,imgs[0,1,0],imgs[0,1,1],imgs[1,1,0],imgs[1,1,1]]
        labels=["共用基线","候选 −1","候选 +1","随机871 −1","随机871 +1"]
        for j,i in enumerate(ids):
            for k,y in enumerate(selected):
                ax=aa[k,j]
                ax.imshow(np.clip((y[i].transpose(1,2,0)+1)/2,0,1),interpolation="nearest")
                ax.set(xticks=[],yticks=[])
                ax.spines[:].set_visible(False)
                if j==0:
                    ax.set_ylabel(labels[k],rotation=0,ha="right",va="center")
                if k==0:
                    ax.set_title(f"#{i}",fontsize=9)
                if k==4:
                    ax.set_xlabel(f"{gap[i]:+.3f}",fontsize=8)
        fig.text(.075,.95,"同图对照：实际终图与未按预期得分的示例",fontsize=17,fontweight="bold")
        fig.text(.10,.885,"预先固定的前 4 根",fontsize=12)
        fig.text(.55,.885,"候选方向主剂量端点效应最低的 4 根",fontsize=12)
        fig.subplots_adjust(left=.11,right=.98,top=.81,bottom=.12,wspace=.04,hspace=.10)
        fig.text(.075,.033,"同列的起点及去噪创新噪声逐步一致。底部为 ResNet 在候选方向的正端点减负端点船减飞机分差。",fontsize=9,color="#465a64")
        fig.savefig(folder/"配对终图.png",dpi=145)
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    draw(p.parse_args().out)
