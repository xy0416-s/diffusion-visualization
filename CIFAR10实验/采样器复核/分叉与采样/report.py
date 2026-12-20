"""Rescore final images, compare variance settings and recompute root-level inference."""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

from sampling import B, BASE, HERE, N, OLD, ROOT_SEEDS, SETTINGS, TIMES, digest, initial, scheduler
from evaluator import evaluate_images, load_evaluators
from features import dataset

PAIRS = np.triu_indices(B, 1)
METHODS = ("legacy_cnn", "hog_svm", "resnet56")
INTERVAL = (.025, .975)
STEPS = np.arange(980,-1,-20)


def texture(x):
    """Mean absolute first differences and a secondary radial FFT power ratio."""
    dh = np.abs(np.diff(x, axis=-1)).mean((1,2,3))
    dv = np.abs(np.diff(x, axis=-2)).mean((1,2,3))
    # Center each channel and apply the same finite 32x32 DFT to all conditions.
    centered = x - x.mean((2,3),keepdims=True)
    power = np.abs(np.fft.fft2(centered,axes=(-2,-1)))**2
    freq = np.fft.fftfreq(32)
    hi = np.hypot(freq[:,None],freq[None,:]) >= .25
    total = power.sum((1,2,3))
    frac = np.divide(power[:,:,hi].sum((1,2)),total, out=np.zeros_like(total),where=total>0)
    return np.column_stack((dh,dv,(dh+dv)/2,frac))


def load_strong():
    path = HERE.parent / "评价器" / "score.py"
    spec = importlib.util.spec_from_file_location("strong_cifar_score",path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(path.parent))
    spec.loader.exec_module(mod)
    return mod.predict_proba


def all_scores(models,strong,imgs):
    x = imgs.reshape(-1,3,32,32)
    old = evaluate_images(*models, x)
    new = np.asarray(strong(x))
    np.testing.assert_equal(new.shape,(len(x),10))
    np.testing.assert_allclose(new.sum(1),1,atol=2e-5)
    if not np.isfinite(new).all():
        raise ValueError("Invalid probabilities")
    return np.stack([a.reshape((*imgs.shape[:-3],10)) for a in (*old,new)])


def read_paths(out):
    arrays, curves = {}, {}
    for name, (count, var) in SETTINGS.items():
        with np.load(out/(name+".npz")) as f:
            np.testing.assert_array_equal(f["initial"], initial()[0].numpy())
            np.testing.assert_array_equal(f["root_seed"], ROOT_SEEDS)
            np.testing.assert_array_equal(f["steps"],scheduler(count,var).timesteps.numpy())
            np.testing.assert_equal(f["variance_type"].item(),var)
            curves[name] = f["rng_trace"]
            arrays[name] = f["final"]
            if not np.isfinite(arrays[name]).all() or np.abs(arrays[name]).max() > 1.001:
                raise ValueError("Invalid sampled image")
    np.testing.assert_array_equal(curves["small50"],curves["large50"])
    with np.load(OLD/"paths.npz") as old, np.load(out/"branches.npz") as new:
        old_final = old["final"]
        np.testing.assert_array_equal(old["initial"], initial()[0][:48].numpy())
        # Batches of 16 and 32 may exhibit device roundoff on the final 16 roots.
        old_max_error = float(np.max(np.abs(old["root_final"] - arrays["large50"][:48])))
        if not np.isfinite(old_max_error):
            raise ValueError("Non-finite replay error")
        np.testing.assert_array_equal(old["branch_seed"],new["branch_seed"][:,:48])
        np.testing.assert_array_equal(new["times"],TIMES)
        np.testing.assert_array_equal(new["roots"], np.arange(N))
        seeds=np.stack([(824000+1000*i+np.arange(N*B)).reshape(N,B) for i in range(len(TIMES))])
        np.testing.assert_array_equal(new["branch_seed"],seeds)
        first, new_final=new["first_step"],new["final"]
        np.testing.assert_equal(new_final.shape,(4,N,B,3,32,32))
        if (not np.isfinite(new_final).all() or np.abs(new_final).max()>1.001
                or not np.isfinite(first).all()):
            raise ValueError("Invalid result")
        if np.any(np.square(first[:,:,PAIRS[0]]-first[:,:,PAIRS[1]]).mean((-1,-2,-3)) == 0):
            raise ValueError("Two cloned branches did not split")
    with np.load(out/"branch_states.npz") as f, np.load(out/"roots_t480.npz") as c:
        np.testing.assert_array_equal(f["states"][TIMES.index(480)],c["states"])
        np.testing.assert_array_equal(c["root_seed"], ROOT_SEEDS)
        np.testing.assert_array_equal(c["steps"],STEPS)
        np.testing.assert_equal(c["variance_type"].item(),"fixed_small")
    return arrays, old_final, new_final, old_max_error


def agreement(labels, idx):
    rows = (labels[:, PAIRS[0]]==labels[:, PAIRS[1]]).mean(1)
    count = (labels[:,:,None]==np.arange(10)).mean(1)
    chance = np.square(count.mean(0)).sum()
    excess = rows.mean() - chance
    boot = rows[idx].mean(1) - np.square(count[idx].mean(1)).sum(1)
    return float(rows.mean()),float(chance),float(excess),boot


def as_bytes(rows):
    buf = io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def compute(out):
    torch.set_num_threads(3)
    groups, old, new, err = read_paths(out)
    x, _, ids = dataset()
    groups["real"] = x[-2000:].numpy()
    strong = load_strong()
    models = load_evaluators(OLD)
    arrays = {"real_ids":ids[-2000:], "root_seed":ROOT_SEEDS}
    summaries,paired = [],[]
    measures=("horizontal_abs","vertical_abs","mean_abs","fft_frac_ge_quarter")
    by_group={}
    for key,imgs in groups.items():
        scores=all_scores(models,strong,imgs)
        arrays["scores_"+key]=scores
        tex=texture(imgs)
        arrays["texture_"+key]=tex
        data = {k:v for k,v in zip(measures,tex.T)}
        data.update({f"frog_{m}":(scores[i].argmax(-1)==6).astype(float) for i,m in enumerate(METHODS)})
        by_group[key]=data
        summaries.append(dict(group=key,n=len(imgs),**{k:float(v.mean()) for k,v in data.items()}))
    draws=np.random.default_rng(9145).integers(N,size=(3000,N))
    for a,b in (("small50","large50"),("native1000","large50"),("small50","native1000")):
        for name in by_group[a]:
            diff=by_group[a][name]-by_group[b][name]
            low,high=np.quantile(diff[draws].mean(1),INTERVAL)
            paired.append(dict(first=a,second=b,metric=name,delta=diff.mean(),low95=low,high95=high))
    scored_old=all_scores(models,strong,old)
    scored_new=all_scores(models,strong,new)
    with np.load(OLD/"scores.npz") as oscores:
        np.testing.assert_allclose(scored_old[0],oscores["cnn_prob"],rtol=2e-5,atol=2e-7)
        np.testing.assert_allclose(scored_old[1],oscores["svm_score"],rtol=2e-5,atol=2e-7)
    arrays.update(large50_branch_scores=scored_old,small50_branch_scores=scored_new)
    all_rows,contrasts,changes = [],[],[]
    outcomes={}
    for tag,image,score in (("small50",new,scored_new),("small50_common48",new[:,:48],scored_new[:,:,:48]),
                            ("large50_common48",old,scored_old)):
        n=image.shape[1]
        idx=np.random.default_rng(9145).integers(n,size=(3000,n))
        labels=score.argmax(-1)
        means={}
        for i,t in enumerate(TIMES):
            dif=image[i,:,PAIRS[0]]-image[i,:,PAIRS[1]]
            pixel_rms=np.sqrt(np.square(dif).mean((-1,-2,-3))).mean()
            for k,name in enumerate(METHODS):
                lab=labels[k,i]
                agree,chance,excess,boot=agreement(lab,idx)
                means[k,i]=(excess,boot)
                lo,hi=np.quantile(boot,INTERVAL)
                all_rows.append(dict(setting=tag,method=name,n=n,t=t,agreement=agree,chance=chance,excess=excess,
                                excess_lo=lo,excess_hi=hi,px_rms=pixel_rms,frog=(lab==6).mean(),
                                disagreement_with_resnet=(lab!=labels[2,i]).mean()))
        for k,name in enumerate(METHODS):
            a,b=means[k,3],means[k,0]
            d,boot=a[0]-b[0],a[1]-b[1]
            lo,hi=np.quantile(boot,INTERVAL)
            contrasts.append(dict(setting=tag,method=name,n=n,delta_excess=d,low95=lo,high95=hi))
            outcomes[tag,name]=(d,boot)
    for name in METHODS:
        a,b=outcomes["small50_common48",name],outcomes["large50_common48",name]
        lo,hi=np.quantile(a[1]-b[1],INTERVAL)
        changes.append(dict(first="small50",second="large50",method=name,common_roots=48,
                            difference_in_delta_excess=a[0]-b[0],low95=lo,high95=hi))
    v=[]
    for t in (*TIMES,40,20):
        vs,vl=(float(scheduler(50,m)._get_variance(t)) for m in ("fixed_small","fixed_large"))
        v.append(dict(t=t,prev_t=t-20,small_variance=vs,large_variance=vl,large_over_small=vl/vs))
    return arrays,{"samplers.csv":summaries,"quality_paired.csv":paired,"branching.csv":all_rows,
                   "branch_contrasts.csv":contrasts,"sampler_interaction.csv":changes,"variance.csv":v},err


def run(out,verify):
    arrays,tables,err=compute(out)
    checks={k:digest(out/(k+".npz")) for k in (*SETTINGS,"branches","branch_states","roots_t480")}
    for k in (*SETTINGS,"branches"):
        stage=json.loads((out/(k+".json")).read_text())
        if stage["result_sha256"] != checks[k]:
            raise ValueError("Mismatch in generation hash for "+k)
    refs={str(p.relative_to(BASE)):digest(p) for p in (OLD/"paths.npz",OLD/"cnn.pt",OLD/"hog_svm.joblib",
          HERE.parent/"评价器"/"score.py",HERE/"固定方案.md",HERE/"report.py")}
    md=dict(inputs=checks,references=refs,large50_original_48_max_abs_pixel_error=err)
    path=out/"scores.npz"
    if verify:
        with np.load(path) as f:
            if set(f.files)!=set(arrays):
                raise ValueError("Score keys differ")
            for key,val in arrays.items():
                np.testing.assert_array_equal(f[key],val)
        recorded = json.loads((out/"verification.json").read_text())
        if recorded["inputs"] != checks or recorded["large50_original_48_max_abs_pixel_error"] != err:
            raise ValueError("Mismatch in sampling inputs or legacy replay")
        for key, expected in refs.items():
            if recorded["references"].get(key) != expected:
                if key.endswith(".py"):
                    print(f"Implementation provenance differs ({key}); verifying numerical outputs.")
                else:
                    raise ValueError("Changed protocol, template or evaluator weights: " + key)
        for name,rows in tables.items():
            if (out/name).read_bytes()!=as_bytes(rows):
                raise ValueError(name)
    else:
        np.savez_compressed(path,**arrays)
        for name,rows in tables.items():
            (out/name).write_bytes(as_bytes(rows))
        (out/"verification.json").write_text(json.dumps(md,indent=2)+"\n")
    print("Verified common initial states, common 50-step RNG, 1024 corrected fork images, 768 old scores, 3 evaluators, 3 sampling settings.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dir",type=Path,default=HERE)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    run(a.dir,a.verify)
