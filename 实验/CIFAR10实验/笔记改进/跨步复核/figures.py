"""Plot class-specific margins on held-out images and prespecified original cat examples."""
import argparse
import csv
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cifar-xfer-plot"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import HERE, NAMES, margins
from extract import images_and_ids


def overview(folder):
    with np.load(folder / "scores.npz") as data:
        scores, y = data["scores"][1:, :2, 1], data["y"][1]
    with (folder / "class_changes.csv").open() as f:
        rows = {r["group"]: r for r in csv.DictReader(f) if r["noise"] == "144+145" and r["cohort"] == "holdout"}
    x = np.arange(10)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True, layout="constrained")
    colors = ("#427ba2", "#b34f24")
    for mi, (label, offset, color) in enumerate(zip(("Direct", "Mean-corrected"), (-.15, .15), colors)):
        margin = margins(scores[:,mi], y)
        quants = np.array([np.percentile(margin[:, y == c],[25,50,75]) for c in x]).T
        left.errorbar(quants[1], x+offset, xerr=[quants[1]-quants[0], quants[2]-quants[1]],
                      fmt="o", ms=4, color=color, capsize=2, label=label)
    order = [rows[k] for k in NAMES]
    vals = 100*np.array([float(r["delta"]) for r in order])
    low = 100*np.array([float(r["lo95"]) for r in order])
    hi = 100*np.array([float(r["hi95"]) for r in order])
    right.barh(x, vals, color=np.where(vals<0, "#b34f24", "#3a8469"), height=.49)
    right.errorbar(vals, x, xerr=[vals-low,hi-vals], color="#303339", fmt="none", capsize=3)
    for ax in (left,right):
        ax.axvline(0, color="#444", lw=.8, ls="--")
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    left.set(yticks=x, yticklabels=NAMES, xlabel="True-class margin (median and IQR)",
             title="Frozen t=100 class boundary")
    left.invert_yaxis()
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.095), ncol=2, fontsize=9)
    right.set(xlabel="Recall change (percentage points; 95% CI)", title="Mean correction at t=0")
    fig.suptitle("New CIFAR-10 holdout | 200 images per class, two noise draws per image", fontsize=13)
    fig.savefig(folder / "holdout_margin.png", dpi=165)
    plt.close(fig)


def cats(folder):
    raw, labels, all_ids = images_and_ids()
    with np.load(folder / "scores.npz") as d:
        guess = d["scores"][0,:2,0].argmax(-1)
        ids, y = d["ids"][0], d["y"][0]
    np.testing.assert_array_equal(all_ids[5000:7000], ids)
    np.testing.assert_array_equal(labels[5000:7000], y)
    masks = [(y == 3) & (guess[0] == 3) & (guess[1] != 3), (y == 3) & (guess[0] == 3) & (guess[1] == 3)]
    fig, axes = plt.subplots(2,8,figsize=(12.4,4.3))
    fig.subplots_adjust(left=.055,right=.99,top=.84,bottom=.12,wspace=.25,hspace=.63)
    rows = []
    for i, (mask, tag) in enumerate(zip(masks, ("became_wrong","stayed_correct"))):
        indices = sorted(np.flatnonzero(mask), key=lambda j:int(ids[j]))[:8]
        for ax in axes[i]:
            ax.axis("off")
        for ax,j in zip(axes[i],indices):
            ax.imshow(raw[5000+j].transpose(1,2,0), interpolation="nearest")
            ax.set_title(f"#{ids[j]}",fontsize=9,loc="center")
            ax.text(.5,-.08,f"{NAMES[guess[0,j]]} → {NAMES[guess[1,j]]}",ha="center",va="top",transform=ax.transAxes,fontsize=8)
            rows.append(dict(status=tag,official_id=int(ids[j]),actual="cat",direct=NAMES[guess[0,j]],centered=NAMES[guess[1,j]]))
    fig.suptitle("Original test set, seed 43 | True cats sorted by official ID",fontsize=15)
    fig.text(.012,.65,"Became wrong", rotation=90,va="center",fontsize=9)
    fig.text(.012,.24,"Stayed correct", rotation=90,va="center",fontsize=9)
    fig.savefig(folder / "cat_examples.png",dpi=150)
    plt.close(fig)
    with (folder / "cat_examples.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE)
    folder=cli.parse_args().out
    overview(folder)
    cats(folder)
