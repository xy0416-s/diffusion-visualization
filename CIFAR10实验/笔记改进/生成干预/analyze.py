"""Independent image scores, paired uncertainty and examples for DDPM interventions."""
import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cifar-geometry-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervene import HERE, BRANCH, BASE, NAMES, WINDOW, SEEDS, directions, digest
sys.path.insert(0, str(BRANCH))
from evaluator import load_evaluators, evaluate_images


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def intervals(x, resample):
    return dict(mean=float(np.mean(x)), low95=float(np.quantile(x[resample].mean(1),.025)),
                high95=float(np.quantile(x[resample].mean(1),.975)))


def plots(folder, images, baseline, roots, cnn, contrast):
    plt.rcParams.update({"font.family":["Arial","Hiragino Sans GB","Heiti SC","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10,"text.color":"#243c4b"})
    gap = cnn[0,1,:,8] - cnn[0,1,:,0] - cnn[0,0,:,8] + cnn[0,0,:,0]
    groups = [np.arange(4),np.argsort(gap,kind="stable")[:4]]
    fig,axes = plt.subplots(5,8,figsize=(12,7.0))
    fig.subplots_adjust(left=.086,right=.99,top=.81,bottom=.077,hspace=.095,wspace=.06)
    fig.text(.045,.947,"加入船减飞机方向后，终图怎样变化？",fontsize=20,weight="bold")
    fig.text(.045,.894,"每列的基线与正负条件共享同一条轨迹和后续噪声。下方数字为 CNN 船减飞机评分的正端点减负端点。")
    fig.text(.122,.842,"固定编号前四根",fontsize=12,weight="bold")
    fig.text(.575,.842,"候选方向端点差最小的四根",fontsize=12,weight="bold")
    view = (baseline,images[0,0],images[0,1],images[1,0],images[1,1])
    for j,i in enumerate(np.concatenate(groups)):
        for k, title in enumerate(("基线","候选 −1","候选 +1","随机 871 −1","随机 871 +1")):
            ax=axes[k,j]
            ax.imshow(np.clip((view[k][i].transpose(1,2,0)+1)/2,0,1),interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if j==0:
                ax.set_ylabel(title,rotation=0,ha="right",va="center",labelpad=4)
            if k==0:
                ax.set_title(f"#{roots[i]}",fontsize=9,pad=2)
            if k==4:
                ax.set_xlabel(f"{gap[i]:+.1e}")
    fig.savefig(folder/"配对终图.png",dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.2))
    order=["class_difference","random_871","random_872","random_873","class_minus_mean_random"]
    labels=["船减飞机","随机871","随机872","随机873","候选减随机均值"]
    for i,k in enumerate(order):
        r=next(item for item in contrast if item["evaluator"]=="CNN" and item["comparison"]==k)
        ax.errorbar(r["mean"],i,xerr=[[r["mean"]-r["low95"]],[r["high95"]-r["mean"]]],fmt="o",
                    color="#127381" if i in (0,4) else "#8e643d",capsize=4)
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.axvline(0,color="#7b8a93",ls="--",lw=.9)
    ax.set_xlabel("船概率减飞机概率的端点差（+1 减 −1）")
    ax.set_title("48 条反向轨迹的配对均值与 95% 区间")
    ax.grid(axis="x",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder/"方向对照.png",dpi=150)
    plt.close(fig)


def main(folder, verify):
    torch.set_num_threads(3)
    meta=json.loads((folder/"sampling.json").read_text())
    assert meta["zero_equals_baseline"] and meta["forward_counts_per_t"]=={str(t):48 for t in WINDOW}
    assert meta["roots_sha256"] == digest(BRANCH/"roots_t140.npz")
    sources = [BASE/"results/ddpm_100.npz",BASE/"results/split.npz",BASE/"data/scheduler_config.json",
               BASE/"data/config.json",BRANCH/"generate.py",HERE/"intervene.py",HERE/"固定方案.md"]
    assert meta["inputs"] == {p.name:digest(p) for p in sources}
    assert digest(folder/"outputs.npz")==meta["output_sha256"]
    with np.load(folder/"outputs.npz") as z:
        roots,images,baseline=z["roots"],z["images"],z["baseline"]
        np.testing.assert_array_equal(roots,np.arange(48))
        np.testing.assert_array_equal(z["zero"],baseline)
        np.testing.assert_array_equal(z["vectors"],directions().numpy())
        np.testing.assert_array_equal(z["names"],NAMES)
        np.testing.assert_array_equal(z["signs"],[-1,1])
        np.testing.assert_array_equal(z["window"],WINDOW)
        np.testing.assert_array_equal(z["suffix_seeds"],885000+roots)
    np.testing.assert_allclose(meta["direction_l2"],meta["direction_l2"][0],rtol=1e-6)
    assert images.shape==(4,2,48,3,32,32)
    cnn_model,svm_model=load_evaluators(BRANCH)
    inputs=np.concatenate([baseline,images.reshape(-1,3,32,32)])
    cp,ss=evaluate_images(cnn_model,svm_model,inputs)
    assert np.isfinite(cp).all() and np.isfinite(ss).all()
    np.testing.assert_allclose(cp.sum(-1),1,atol=2e-6)
    base_cnn,base_svm=cp[:48],ss[:48]
    cnn,svm=(arr[48:].reshape(4,2,48,10) for arr in (cp,ss))
    resample=np.random.default_rng(42).integers(0,48,size=(5000,48))
    per_root=[]
    contrast=[]
    for evaluator,scores in (("CNN",cnn),("SVM",svm)):
        gaps=scores[:,:,:,8].astype(float)-scores[:,:,:,0]
        signed=gaps[:,1]-gaps[:,0]
        for label, effect in zip((*NAMES,"class_minus_mean_random"),[*signed,signed[0]-signed[1:].mean(0)],strict=True):
            contrast.append(dict(evaluator=evaluator,comparison=label,**intervals(effect,resample),
                                 mean_abs=float(np.abs(effect).mean()),positive=int((effect>0).sum()),
                                 negative=int((effect<0).sum()),ties=int((effect==0).sum())))
        for d,name in enumerate(NAMES):
            for r in range(len(roots)):
                per_root.append(dict(evaluator=evaluator,direction=name,root=int(roots[r]),
                                     minus_score=float(gaps[d,0,r]),plus_score=float(gaps[d,1,r]),
                                     difference=float(signed[d,r])))
    # Post-hoc sensitivity diagnostic on the same roots. No pseudocount or clipping.
    target = cnn[:, :, :, [8, 0]].astype(np.float64)
    if np.any(target <= 0):
        raise ValueError("A target probability underflowed; use model logits for this diagnostic")
    log_odds = np.log(target[..., 0]) - np.log(target[..., 1])
    log_endpoint = log_odds[:, 1] - log_odds[:, 0]
    log_contrasts = []
    for label, effect in zip((*NAMES, "class_minus_mean_random"),
                             [*log_endpoint, log_endpoint[0]-log_endpoint[1:].mean(0)], strict=True):
        log_contrasts.append(dict(comparison=label, **intervals(effect,resample),
                                  mean_abs=float(np.abs(effect).mean()), positive=int((effect>0).sum()),
                                  negative=int((effect<0).sum()), ties=int((effect==0).sum())))
    # Exclude both target classes when describing changes in other labels.
    keep=[i for i in range(10) if i not in (0,8)]
    endpoint_tv=.5*np.abs(cnn[:,1]-cnn[:,0])[:,:,keep].sum(-1)
    def rms(a, b):
        d=a.astype(np.float64)-b
        return np.sqrt(np.mean(d**2,axis=(-3,-2,-1)))
    diagnostics=[]
    for i,name in enumerate(NAMES):
        for measure,values in [("other_8_half_l1",endpoint_tv[i]),("endpoints_pixel_rms",rms(images[i,1],images[i,0])),
                               ("minus_baseline_rms",rms(images[i,0],baseline)),("plus_baseline_rms",rms(images[i,1],baseline))]:
            diagnostics.append(dict(direction=name,measure=measure,**intervals(values,resample)))
    review = {}
    for label, end, base in (("CNN",cnn,base_cnn),("SVM",svm,base_svm)):
        review[label] = dict(baseline_predicted_counts=np.bincount(base.argmax(1),minlength=10).tolist(),
                             baseline_mean_scores=base.mean(0).tolist(),
                             semantic_endpoint_top1_changes=int((end[0,0].argmax(1)!=end[0,1].argmax(1)).sum()))
    with np.load(BRANCH/"real_test.npz") as real:
        labels = real["y"]
        for label,key in (("CNN","cnn_prob"),("SVM","svm_score")):
            pred = real[key].argmax(1)
            review[label]["real_test_recall"] = {
                name:float((pred[labels==c] == c).mean()) for c,name in ((0,"airplane"),(8,"ship"))}
    review["CNN"]["baseline_median_probs_airplane_ship"] = np.median(base_cnn[:,[0,8]],axis=0).tolist()
    files={"posthoc_log_odds.csv":csv_bytes(log_contrasts), "evaluator_diagnostics.json":(json.dumps(review,indent=2)+"\n").encode(),
           "contrasts.csv":csv_bytes(contrast),"per_root.csv":csv_bytes(per_root),"secondary.csv":csv_bytes(diagnostics)}
    signature=dict(weights={f:digest(BRANCH/f) for f in ("cnn.pt","hog_svm.joblib","evaluator.py","evaluator.json","real_test.npz")},
                   outputs=meta["output_sha256"],bootstrap_unit="root",bootstrap_seed=42,bootstrap_n=5000,
                   score_script_sha256=digest(HERE/"analyze.py"))
    files["score_manifest.json"]=(json.dumps(signature,indent=2)+"\n").encode()
    arrays=dict(roots=roots,cnn=cnn,svm=svm,baseline_cnn=base_cnn,baseline_svm=base_svm)
    if verify:
        for k,b in files.items():
            if (folder/k).read_bytes()!=b:
                raise ValueError(f"Recomputed {k} differs")
        with np.load(folder/"scores.npz") as saved:
            for key, a in arrays.items():
                np.testing.assert_array_equal(a,saved[key])
    else:
        for k,b in files.items():
            (folder/k).write_bytes(b)
        np.savez_compressed(folder/"scores.npz",**arrays)
        plots(folder,images,baseline,roots,cnn,contrast)
    print("Verified 48 baseline and 384 edited outputs, exact zero intervention, three matched-norm controls, 10 prespecified contrasts, 5 post-hoc log-odds contrasts and 16 ancillary measures.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=HERE)
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    main(opts.dir,opts.verify)
