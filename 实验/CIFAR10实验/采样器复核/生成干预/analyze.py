"""Root-paired metrics for the prespecified intervention sweep and its controls."""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

from intervene import HERE, BASE, BRANCH, OLD_B, OLD_C, DOSES, NAMES, NROOTS, WINDOW, SCHEDULE, digest, read_roots, train_directions
from evaluator import load_evaluators, evaluate_images

SCORER = HERE.parent / "评价器"
sys.path.insert(0, str(SCORER))
from score import predict_proba

EVALUATORS = ("ResNet", "old_CNN", "HOG_SVM")
METRICS = ("ship_minus_plane", "log_odds", "top1_ship_minus_plane")


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


def ci(per_root, draws):
    x = np.asarray(per_root, dtype=np.float64)
    lo, hi = np.quantile(x[draws].mean(1), [.025,.975])
    return dict(mean=float(x.mean()), low95=float(lo), high95=float(hi))


def gap(scores, metric):
    if metric == "ship_minus_plane":
        return scores[...,8].astype(float) - scores[...,0]
    if metric == "log_odds":
        target = scores[..., [8,0]].astype(float)
        if np.any(target <= 0):
            raise ValueError("Cannot compute log odds if a target probability underflowed")
        return np.log(target[...,0]) - np.log(target[...,1])
    if metric == "top1_ship_minus_plane":
        pred = scores.argmax(-1)
        return (pred==8).astype(float) - (pred==0)
    raise ValueError(metric)


def summarize(evaluations, baselines, images, baseline):
    n = len(baseline)
    draws = np.random.default_rng(42).integers(0,n,(5000,n))
    contrasts, transition, sanity, roots, pixels = [], [], [], [], []
    for label, s, base in zip(EVALUATORS, evaluations, baselines, strict=True):
        baseline_prediction = base.argmax(-1)
        sanity.append(dict(evaluator=label, n=n, airplane=int((baseline_prediction==0).sum()),
                           ship=int((baseline_prediction==8).sum()), frog=int((baseline_prediction==6).sum()),
                           median_airplane_score=float(np.median(base[:,0])), median_ship_score=float(np.median(base[:,8]))))
        for metric in METRICS:
            if label == "HOG_SVM" and metric == "log_odds":
                continue
            vals = gap(s, metric)                  # direction, dose, sign, root
            delta = vals[:,:,1] - vals[:,:,0]
            for j,dose in enumerate(DOSES):
                stats = [*delta[:,j], delta[0,j] - delta[1:,j].mean(0)]
                for name, per in zip((*NAMES,"candidate_minus_mean_random"), stats, strict=True):
                    contrasts.append(dict(evaluator=label, metric=metric, dose=dose, comparison=name,
                                          **ci(per,draws), mean_abs=float(np.abs(per).mean()),
                                          positive=int((per>0).sum()), negative=int((per<0).sum()), ties=int((per==0).sum())))
                if metric=="ship_minus_plane":
                    for i in range(n):
                        roots.append(dict(evaluator=label, dose=dose, root=i,
                                          baseline=float(gap(base[i],metric)), minus=float(vals[0,j,0,i]),
                                          plus=float(vals[0,j,1,i]), candidate_endpoint=float(delta[0,j,i]),
                                          mean_random_endpoint=float(delta[1:,j,i].mean()),
                                          contrast=float(stats[-1][i])))
        for d,name in enumerate(NAMES):
            for j,dose in enumerate(DOSES):
                pred = s[d,j].argmax(-1)
                minus, plus = pred
                tab = np.bincount(minus*10+plus, minlength=100).reshape(10,10)
                shp = int(np.sum(plus==8) - np.sum(minus==8))
                pln = int(np.sum(plus==0) - np.sum(minus==0))
                transition.append(dict(evaluator=label, direction=name, dose=dose, n=n,
                                        minus_ship=int((minus==8).sum()),plus_ship=int((plus==8).sum()),
                                        minus_plane=int((minus==0).sum()),plus_plane=int((plus==0).sum()),
                                        net_ship=shp, net_plane=pln, ship_minus_plane_net=shp-pln,
                                        airplane_to_ship=int(tab[0,8]),ship_to_airplane=int(tab[8,0]),
                                        top1_changes=int((plus!=minus).sum()),
                                        baseline_to_plus_changes=int((plus!=baseline_prediction).sum()),
                                        baseline_to_minus_changes=int((minus!=baseline_prediction).sum()),
                                        transition_matrix_json=json.dumps(tab.tolist(),separators=(",",":"))))
    def rms(a,b):
        return np.sqrt(np.mean((a.astype(float) - b)**2, axis=(1,2,3)))
    for d,name in enumerate(NAMES):
        for j,dose in enumerate(DOSES):
            m,p=images[d,j]
            s=evaluations[0][d,j]  # independent ResNet
            tv = .5 * np.abs(s[1]-s[0])[:,[1,2,3,4,5,6,7,9]].sum(1)
            for key,x in (("rms_plus_minus",rms(p,m)),("rms_baseline_minus",rms(m,baseline)),
                          ("rms_baseline_plus",rms(p,baseline)),("half_L1_other_8_probs",tv)):
                pixels.append(dict(direction=name, dose=dose, measure=key, **ci(x,draws)))
    return {"contrasts.csv":contrasts, "transitions.csv":transition, "sensitivity.csv":sanity,
            "per_root.csv":roots, "secondary.csv":pixels}


def checked_outputs(folder):
    meta = json.loads((folder/"sampling.json").read_text())
    read_roots(BRANCH/"roots_t480.npz")
    np.testing.assert_array_equal(meta["steps"], SCHEDULE)
    np.testing.assert_array_equal(meta["window"], WINDOW)
    if not meta["zero_equals_base"] or meta["variance_type"] != "fixed_small" or len(meta["noise_digests"]) != 25:
        raise ValueError("Sampling control missing")
    if meta["sources"]["roots_t480.npz"] != digest(BRANCH/"roots_t480.npz") or meta["output_sha256"] != digest(folder/"outputs.npz"):
        raise ValueError("Wrong roots or endpoints")
    vectors, scales = train_directions()
    for time, stats in scales.items():
        for k, x in stats.items():
            np.testing.assert_allclose(meta["dose_scale"][time][k], x, rtol=1e-9)
    with np.load(folder/"outputs.npz") as z:
        img,b=z["images"],z["baseline"]
        np.testing.assert_array_equal(z["zero"], b)
        np.testing.assert_array_equal(z["roots"], np.arange(NROOTS))
        np.testing.assert_array_equal(z["doses"], DOSES)
        np.testing.assert_array_equal(z["names"], NAMES)
        np.testing.assert_array_equal(z["signs"], [-1,1])
        np.testing.assert_array_equal(z["window"], WINDOW)
        np.testing.assert_array_equal(z["vectors"], vectors)
        np.testing.assert_array_equal(z["suffix_seeds"], np.arange(NROOTS)+885000)
    if img.shape != (4,3,2,NROOTS,3,32,32) or b.shape != (NROOTS,3,32,32) or not np.isfinite(img).all():
        raise ValueError("Incorrect endpoint archive")
    return img,b


def evaluate(images):
    cnn, svm = load_evaluators(OLD_B)
    s, h = evaluate_images(cnn, svm, images)
    strong = np.asarray(predict_proba(images))
    for p in [strong,s]:
        if p.shape != (len(images),10) or np.any(p<0) or not np.isfinite(p).all():
            raise ValueError("Invalid classifier probabilities")
        np.testing.assert_allclose(p.sum(1),1,atol=3e-6)
    return strong,s,h


def old_baseline_check(new_base):
    """Same 48 starting seeds but different root paths/suffix windows; diagnostic only."""
    with np.load(OLD_C/"outputs.npz") as original:
        archived = original["baseline"]
        np.testing.assert_array_equal(original["roots"], np.arange(48))
    old = evaluate(archived)
    rows = []
    for model, before, after in zip(EVALUATORS, old, new_base, strict=True):
        for setting, vals in (("old_50_large_t140",before),("new_50_small_t480_first48",after[:48])):
            counts = np.bincount(vals.argmax(1), minlength=10)
            rows.append(dict(evaluator=model, setting=setting, n=len(vals), n_plane=int(counts[0]),
                             n_ship=int(counts[8]), n_frog=int(counts[6]),
                             median_plane_score=float(np.median(vals[:,0])),
                             median_ship_score=float(np.median(vals[:,8]))))
    return rows


def run(folder, verify):
    torch.set_num_threads(3)
    imgs,b=checked_outputs(folder)
    probs=evaluate(np.concatenate([b, imgs.reshape(-1,3,32,32)]))
    base=[p[:NROOTS] for p in probs]
    end=[p[NROOTS:].reshape(4,3,2,NROOTS,10) for p in probs]
    rows=summarize(end,base,imgs,b)
    rows["old_new_baselines.csv"]=old_baseline_check(base)
    outputs={k:csv_bytes(v) for k,v in rows.items()}
    arrays = dict(roots=np.arange(NROOTS), doses=DOSES, names=NAMES,
                  **{k:v for k,v in zip(EVALUATORS,end,strict=True)},
                  **{"baseline_"+k:v for k,v in zip(EVALUATORS,base,strict=True)})
    meta=dict(outputs_sha256=digest(folder/"outputs.npz"), model_sha256={p.name:digest(p) for p in
              [OLD_B/"cnn.pt", OLD_B/"hog_svm.joblib", *sorted(SCORER.glob("*.pt"))]},
              primary="ResNet / ship_minus_plane / dose=1.0 / candidate_minus_mean_random",
              root_bootstrap_seed=42, root_bootstrap_draws=5000)
    outputs["scoring.json"]=(json.dumps(meta,indent=2)+"\n").encode()
    if verify:
        for filename, data in outputs.items():
            if (folder/filename).read_bytes()!=data:
                raise ValueError(f"Recomputed {filename} differs")
        with np.load(folder/"scores.npz") as saved:
            np.testing.assert_equal(sorted(saved.files),sorted(arrays))
            for k,val in arrays.items():
                np.testing.assert_array_equal(saved[k],val)
    else:
        for filename,data in outputs.items():
            (folder/filename).write_bytes(data)
        np.savez_compressed(folder/"scores.npz",**arrays)
    test=[r for r in rows["contrasts.csv"] if r["evaluator"]=="ResNet" and r["metric"]=="ship_minus_plane"
          and r["comparison"]=="candidate_minus_mean_random"]
    print(test, flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=HERE)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    run(args.out,args.verify)
