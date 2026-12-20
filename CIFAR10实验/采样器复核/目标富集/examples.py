"""Make a per-trajectory audit table and show fixed examples from both screening strata."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "评价器"))
from score import predict_proba

NAMES = ["飞机","汽车","鸟","猫","鹿","狗","蛙","马","船","卡车"]


def main():
    torch.set_num_threads(2)
    with np.load(HERE / "results.npz") as f:
        ids = f["selected"]
        base_img = f["neutral"][ids]
        edited = f["images"]
    p = predict_proba(edited.reshape(-1,3,32,32)).reshape(4,2,len(ids),10).astype(np.float64)
    base = predict_proba(base_img)
    pred = p[0].argmax(-1)
    endpoint = np.diff(p[...,8]-p[...,0], axis=1)[:,0]
    with (HERE/"per_root.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pool_index", "screen_class", "base_prediction", "minus_prediction", "plus_prediction",
                         "candidate", "random_871", "random_872", "random_873", "candidate_minus_random_mean"])
        for i, sample in enumerate(ids):
            writer.writerow([sample, 0 if i < len(ids)//2 else 8, base[i].argmax(), pred[0,i], pred[1,i],
                             *endpoint[:,i], endpoint[0,i]-endpoint[1:,i].mean()])
    plt.rcParams.update({"font.family":["Arial","Hiragino Sans GB","DejaVu Sans"], "axes.unicode_minus":False})
    fig, axes = plt.subplots(3,6,figsize=(10,6.5))
    fig.subplots_adjust(left=.10,right=.97,top=.8,bottom=.1,hspace=.22,wspace=.19)
    samples = [0,1,2,len(ids)//2,len(ids)//2+1,len(ids)//2+2]
    for j,i in enumerate(samples):
        for k,(x,label) in enumerate(((base_img[i], base[i].argmax()), (edited[0,0,i],pred[0,i]), (edited[0,1,i],pred[1,i]))):
            ax = axes[k,j]
            ax.imshow((x.transpose(1,2,0)*.5+.5).clip(0,1), interpolation="nearest")
            ax.set(xticks=[],yticks=[], xlabel=NAMES[label])
            ax.xaxis.labelpad = 1
            if k==0:
                ax.set_title(f"根 {ids[i]}",fontsize=10)
            if j==0:
                ax.set_ylabel(("未干预","负一倍","正一倍")[k],rotation=0,ha="right",va="center",labelpad=8)
    fig.suptitle("提高目标评分后，同一轨迹的三个终图",x=.10,ha="left",fontsize=17)
    fig.text(.10,.875,"两组各显示按未编辑旧 CNN 筛选分数排序的前三根。图下标签取独立 ResNet-56 的最高预测。",fontsize=10)
    fig.text(.10,.025,"左三列来自飞机评分组，右三列来自船评分组。筛选组别和预测均不是人工真值。",fontsize=9,color="#405a65")
    fig.savefig(HERE/"富集配对终图.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
