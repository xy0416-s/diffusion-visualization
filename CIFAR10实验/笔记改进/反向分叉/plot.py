"""Plot root-clustered agreement and fixed, unselected branching examples."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = ["#006c78", "#a45612"]
SHORT = ["airplane","auto","bird","cat","deer","dog","frog","horse","ship","truck"]


def image(x):
    return np.clip((x.transpose(1,2,0)+1)/2,0,1)


def main():
    with (HERE/"agreement.csv").open() as f:
        rows = list(csv.DictReader(f))
    with plt.rc_context({"font.family":"DejaVu Sans","axes.spines.right":False,"axes.spines.top":False}):
        fig, axes = plt.subplots(1,3,figsize=(12,3.9))
        sets = [[r for r in rows if r["evaluator"] == name] for name in ("cnn","hog_svm")]
        for i, group in enumerate(sets):
            name = ["CNN","HOG + SVM"][i]
            def series(key):
                return np.asarray([float(r[key]) for r in group])
            x = np.arange(4)
            axes[0].plot(x,series("agreement")*100,"o-",color=COLORS[i],label=name)
            axes[0].plot(x,series("chance")*100,":",color=COLORS[i],linewidth=2)
            axes[1].plot(x,series("excess")*100,"o-",color=COLORS[i])
            axes[1].fill_between(x,series("excess_lo")*100,series("excess_hi")*100,color=COLORS[i],alpha=.12)
        pix=sets[0]
        axes[2].plot(x,[float(r["branch_pixel_rms"]) for r in pix],"o-",color="#545284")
        axes[2].fill_between(x,[float(r["rms_lo"]) for r in pix],[float(r["rms_hi"]) for r in pix],color="#545284",alpha=.15)
        for ax, title in zip(axes, ["Same predicted class (%)","Above marginal chance (pp)","Branch pixel RMS"]):
            ax.set(title=title, xticks=x, xticklabels=["800","480","200","60"], xlabel="Fork timestep (reverse order)")
            ax.grid(axis="y",alpha=.2)
        axes[0].legend(frameon=False)
        axes[1].axhline(0,lw=.8,color="#444")
        fig.suptitle("CIFAR-10  /  Forking the same reverse DDPM state",fontweight="bold")
        fig.text(.04,.015,"Dotted curves show chance from each classifier's predicted class frequencies. Shading shows root-bootstrap pointwise 95% intervals.",fontsize=9)
        fig.tight_layout(rect=(0,.075,1,.935))
        fig.savefig(HERE/"分叉统计.png",dpi=180)
        plt.close(fig)
        with np.load(HERE/"paths.npz") as p, np.load(HERE/"scores.npz") as q:
            states, final = p["states"],p["final"]
            labs = q["cnn_prob"].argmax(-1)
        fig,axes = plt.subplots(8,5,figsize=(8.6,11.8))
        for i,t in enumerate((800,480,200,60)):
            for r in (0,1):
                row=i*2 + r
                for c in range(5):
                    ax=axes[row,c]
                    ax.imshow(image(states[i,r] if not c else final[i,r,c-1]),interpolation="nearest")
                    ax.set_xticks([]); ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    if not c:
                        ax.set_ylabel(f"t={t} | root {r}",fontsize=8)
                    else:
                        ax.set_xlabel(SHORT[labs[i,r,c-1]],fontsize=8)
        for j,title in enumerate(("Shared state","Branch 1","Branch 2","Branch 3","Branch 4")):
            axes[0,j].set_title(title,fontsize=10)
        fig.suptitle("Fixed roots 0 and 1  /  each row shares its starting state",fontsize=14,fontweight="bold",y=.993)
        fig.text(.07,.012,"Text below endpoints gives CNN predictions. Raw state display clipped to [-1, 1]. Generated images have no verified class label.",fontsize=8)
        fig.tight_layout(rect=(.025,.026,1,.983),pad=.28)
        fig.savefig(HERE/"分叉示例.png",dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    main()
