"""Analyze matched CIFAR-10 target/random/global-brightness image endpoints."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CIFAR = HERE.parents[1]
OLD = CIFAR / "采样器复核"
REPEAT = HERE.parent / "干预独立重复"
sys.path.insert(0, str(OLD / "评价器"))
from score import SHA256 as SCORER_SHA256, predict_proba

DIRS = ("category", "random871", "random872", "random873", "brightness")
OTHER = [1, 2, 3, 4, 5, 6, 7, 9]
TOL = dict(rtol=1e-5, atol=1e-6)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def intersection_positions(ids, subset):
    lookup = {int(root): i for i, root in enumerate(ids)}
    if len(lookup) != len(ids) or len(np.unique(subset)) != len(subset):
        raise ValueError("Duplicates in cohort or endpoint archive")
    return np.asarray([lookup[int(root)] for root in subset], dtype=int)


def bootstrap_draws(n, enriched, plan):
    if enriched and n != 64:
        raise ValueError("Two strata of 32 are required")
    groups = np.split(np.arange(n), 2) if enriched else [np.arange(n)]
    rng = np.random.default_rng(plan["seed"])
    return np.concatenate([rng.choice(g, (plan["replicates"], len(g)), replace=True)
                           for g in groups], axis=1)


def estimate(x, draw):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size != draw.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid per-root estimates")
    lo, hi = np.quantile(x[draw].mean(axis=1), [.025, .975])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)]}


def rgb_luma(images):
    """Unit-interval digital luma from already encoded RGB; no gamma decoding."""
    means = images.mean(axis=(-1, -2), dtype=np.float64)
    if means.shape[-1] != 3:
        raise ValueError("Expected RGB endpoints")
    return (.5 * means + .5) @ np.array([.2126, .7152, .0722])


def score_images(img):
    flat = img.reshape(-1, 3, 32, 32)
    return predict_proba(flat).reshape(*img.shape[:-3], 10)


def paired_parts(prob, images):
    """Single direction: two signs × roots × channels (or classes)."""
    if (prob.shape != (2, images.shape[1], 10) or images.shape[0] != 2
        or images.shape[-3:] != (3,32,32)):
        raise ValueError("Expected two matched arms")
    p_minus, p_plus = prob.astype(np.float64)
    q_minus, q_plus = p_minus[:,8] - p_minus[:,0], p_plus[:,8] - p_plus[:,0]
    l_minus, l_plus = rgb_luma(images)
    d = images[1].astype(np.float64) - images[0]
    return dict(q_minus=q_minus, q_plus=q_plus, q_change=q_plus-q_minus,
                luma_minus=l_minus, luma_plus=l_plus, luma_change=l_plus-l_minus,
                px_rms=np.sqrt(np.mean(d*d, axis=(1,2,3))),
                other8_half_l1=.5*np.abs(p_plus[:,OTHER]-p_minus[:,OTHER]).sum(axis=1),
                minus_top1=p_minus.argmax(1), plus_top1=p_plus.argmax(1))


def load_reference(batch):
    """Return matched roots, doses, endpoint archive, baseline, and ordered cohorts."""
    if batch == "original":
        path = OLD/"生成干预"/"outputs.npz"
        if checksum(path) != read_json(path.with_name("sampling.json"))["output_sha256"]:
            raise ValueError("Original archive checksum failed")
        with np.load(path) as f:
            ids, doses, images, base = (f[k] for k in ("roots", "doses", "images", "baseline"))
            np.testing.assert_array_equal(f["names"], ["ship_minus_plane", "random_871", "random_872", "random_873"])
            np.testing.assert_array_equal(f["signs"], [-1,1])
            np.testing.assert_array_equal(f["zero"], base)
        cohorts = {"original_unselected": (ids, False)}
    elif batch == "first":
        path = OLD/"目标富集"/"results.npz"
        if checksum(path) != read_json(path.with_name("provenance.json"))["archive_sha256"]:
            raise ValueError("First screened archive checksum failed")
        with np.load(path) as f:
            ids = f["selected"]
            doses, images, base = np.array([1.]), f["images"][:,None], f["neutral"][ids]
            np.testing.assert_array_equal(f["zero"],base)
        cohorts = {"first_enriched":(ids, True)}
    elif batch == "repeat":
        path = REPEAT/"trajectories.npz"
        if checksum(path) != read_json(path.with_name("run.json"))["archive_sha256"]:
            raise ValueError("Repeat archive checksum failed")
        with np.load(path) as f:
            ids = f["union"]
            doses, images, base = np.array([1.]), f["edited"][:,None], f["neutral"][ids]
            np.testing.assert_array_equal(f["zero"], base)
            selected, unselected = f["selected"], f["unselected"]
            np.testing.assert_array_equal(np.union1d(selected,unselected), ids)
            if np.intersect1d(selected, unselected).size != 14:
                raise ValueError("Unexpected overlap between repeat cohorts")
        cohorts = {"repeat_enriched":(selected, True), "repeat_unselected":(unselected, False)}
    else:
        raise ValueError(batch)
    n = 114 if batch == "repeat" else 64
    if images.shape != (4,len(doses),2,n,3,32,32) or base.shape != (n,3,32,32):
        raise ValueError(f"Unexpected archived shape {batch}")
    return path, ids, doses, images, base, cohorts


def check_old_scores(batch, ids, p, base_prob):
    """The first screened archive has individual margin shifts in CSV, not full probability vectors."""
    if batch == "original":
        with np.load(OLD/"生成干预"/"scores.npz") as f:
            np.testing.assert_array_equal(f["roots"],ids)
            np.testing.assert_allclose(f["ResNet"],p,**TOL)
            np.testing.assert_allclose(f["baseline_ResNet"],base_prob,**TOL)
    elif batch == "repeat":
        with np.load(REPEAT/"classifier_scores.npz") as f:
            np.testing.assert_array_equal(f["union"],ids)
            np.testing.assert_allclose(f["edited"],p[:,0],**TOL)
            np.testing.assert_allclose(f["neutral"][ids],base_prob,**TOL)
    else:
        with (OLD/"目标富集"/"per_root.csv").open() as f:
            rows=list(csv.DictReader(f))
        np.testing.assert_array_equal([int(row["pool_index"]) for row in rows], ids)
        np.testing.assert_array_equal([int(row["screen_class"]) for row in rows], np.repeat([0,8],32))
        scored=p[:,0].astype(np.float64)
        change=np.diff(scored[...,8]-scored[...,0],axis=1)[:,0]
        for j,key in enumerate(("candidate","random_871","random_872","random_873")):
            np.testing.assert_allclose(change[j], [float(row[key]) for row in rows], **TOL)
        np.testing.assert_array_equal(base_prob.argmax(1), [int(row["base_prediction"]) for row in rows])


def summarize(all_parts, pos, ids, enriched, plan):
    n = len(ids)
    draws = bootstrap_draws(n, enriched, plan)
    stats = {}
    rows = [dict(pool_id=int(root), screening_stratum=("plane" if i < 32 else "ship") if enriched else "none")
            for i,root in enumerate(ids)]
    parts = [{k:v[pos] for k,v in part.items()} for part in all_parts]
    for name, v in zip(DIRS, parts, strict=True):
        a,b = v["minus_top1"], v["plus_top1"]
        stats[name] = {k:estimate(v[k], draws) for k in ("q_change","luma_change","px_rms","other8_half_l1")}
        stats[name].update(q_abs_change=estimate(np.abs(v["q_change"]), draws),
                           changed_top1=int(np.sum(a!=b)), plane_to_ship=int(np.sum((a==0)&(b==8))),
                           ship_to_plane=int(np.sum((a==8)&(b==0))))
        for i,row in enumerate(rows):
            for metric,arr in v.items():
                row[name+"_"+metric] = arr[i].item()
    ca, br = parts[0], parts[-1]
    qr=np.stack([v["q_change"] for v in parts[1:4]]).mean(axis=0)
    yr=np.stack([v["luma_change"] for v in parts[1:4]]).mean(axis=0)
    contrast_arrays = dict(target_category_minus_brightness=ca["q_change"]-br["q_change"],
                      target_category_minus_random=ca["q_change"]-qr, target_brightness_minus_random=br["q_change"]-qr,
                      target_random_mean=qr, target_abs_category_minus_abs_brightness=np.abs(ca["q_change"])-np.abs(br["q_change"]),
                      luma_brightness_minus_random=br["luma_change"]-yr, luma_category_minus_random=ca["luma_change"]-yr,
                      luma_random_mean=yr)
    contrasts={k:estimate(v,draws) for k,v in contrast_arrays.items()}
    for i,row in enumerate(rows):
        row.update({k:float(x[i]) for k,x in contrast_arrays.items()})
    return dict(n_roots=n, stratum_sizes=([32,32] if enriched else [n]),
                directions=stats, paired_contrasts=contrasts), rows


def analyze(verify):
    torch.set_num_threads(2)
    plan = read_json(HERE/"protocol.json")
    rows, arrays, tables, sources = [], {}, {}, {}
    for batch in ("original","first","repeat"):
        path, ids, doses, img, base, cohorts = load_reference(batch)
        sources[batch+"_reference"] = checksum(path)
        fpath = HERE/f"control_{batch}.npz"
        sources[batch+"_control"] = checksum(fpath)
        meta = read_json(fpath.with_suffix(".json"))
        if (meta["output_sha256"] != sources[batch+"_control"] or meta["batch"] != batch
                or meta["variance_type"] != "fixed_small" or meta["steps"] != 50
                or not meta["zero_matches_archived_neutral"] or not meta["rng_matches_archived_all_conditions"]):
            raise ValueError(f"Invalid pairing, sampler, or archive digest for {batch}")
        for dependency in ("protocol.json", "direction.npz"):
            source = HERE/dependency
            if meta["sources"][str(source.relative_to(CIFAR))] != checksum(source):
                raise ValueError(f"Control archive uses different {dependency}")
        with np.load(fpath) as f:
            np.testing.assert_array_equal(f["root_ids"],ids)
            np.testing.assert_array_equal(f["doses"],doses)
            np.testing.assert_array_equal(f["signs"],[-1,1])
            np.testing.assert_array_equal(f["baseline"],base)
            control=f["images"]
        if control.shape != img.shape[1:]:
            raise ValueError(f"Incorrect luminance intervention shape for {batch}")
        oldp, newp, basep = score_images(img), score_images(control), score_images(base)
        check_old_scores(batch, ids, oldp, basep)
        arrays.update({batch+"_old":oldp,batch+"_brightness":newp,batch+"_neutral":basep,
                       batch+"_root_ids":ids,batch+"_doses":doses})
        for j,dose in enumerate(doses):
            parts=[paired_parts(oldp[k,j],img[k,j]) for k in range(4)]+[paired_parts(newp[j],control[j])]
            for cohort, (sub,enriched) in cohorts.items():
                summary, block = summarize(parts, intersection_positions(ids,sub), sub, enriched, plan["bootstrap"])
                tables.setdefault(cohort,{})[str(float(dose))]=summary
                rows.extend([dict(cohort=cohort,dose=float(dose),**r) for r in block])
    main=tables["repeat_enriched"]["1.0"]["paired_contrasts"]
    primary=main["target_category_minus_brightness"]
    check=main["luma_brightness_minus_random"]
    metrics=dict(primary_cohort="repeat_enriched", primary_dose=1,
                 primary_target_category_minus_brightness=primary,
                 passed_positive_lower_bound=bool(primary["ci95"][0]>0),
                 manipulation_check_brightness_minus_random_luma=check,
                 manipulated_luma_detectable=bool(check["ci95"][0]>0 or check["ci95"][1]<0),
                 protocol_sha256=checksum(HERE/"protocol.json"), source_sha256=sources, scorer_sha256=SCORER_SHA256,
                 cohorts=tables)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    outputs={"metrics.json":json.dumps(metrics,indent=2,allow_nan=False)+"\n", "per_root.csv":buf.getvalue()}
    archive=HERE/"scores.npz"
    if verify:
        for name,value in outputs.items():
            if (HERE/name).read_text() != value:
                raise ValueError(f"Archived {name} differs from rescoring")
        with np.load(archive) as f:
            if set(f.files)!=set(arrays):
                raise ValueError("Archived score array keys differ")
            for k,v in arrays.items():
                np.testing.assert_array_equal(f[k],v)
    else:
        np.savez_compressed(archive,**arrays)
        for name,value in outputs.items():
            (HERE/name).write_text(value)
    print(json.dumps({k:v for k,v in metrics.items() if k!="cohorts"},indent=2), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Re-score all saved endpoints and verify all outputs")
    analyze(parser.parse_args().verify)
