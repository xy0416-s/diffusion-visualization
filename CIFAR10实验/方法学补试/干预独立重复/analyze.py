"""Re-score saved endpoints and compute the predeclared, root-paired estimates."""
import argparse
import csv
import io
import json

import numpy as np
import torch

from replicate import (CIFAR, DATA, HERE, OLD, OLD_B, SCORER_HASH, WEIGHTS, WINDOW,
                       cohorts, digest, group_seeds, old_probs, rng_hash, streams,
                       train_directions)
from score import predict_proba


def effect_from_probabilities(p):
    if p.ndim != 4 or p.shape[:2] != (4, 2) or p.shape[-1] != 10:
        raise ValueError("Expected directions × signs × independent roots × classes")
    margins = p[..., 8].astype(np.float64) - p[..., 0].astype(np.float64)
    differences = margins[:, 1] - margins[:, 0]
    return differences, differences[0] - differences[1:].mean(0)


def paired_ci(x, groups, bootstrap):
    rng = np.random.default_rng(bootstrap["seed"])
    n = bootstrap["draws"]
    sampled = [rng.choice(ix, (n, len(ix)), replace=True) for ix in groups]
    draw = np.concatenate(sampled, axis=1)
    return np.quantile(x[draw].mean(1), bootstrap["ci"]).tolist()


def root_results(ids, neutral_scores, scores, groups, bootstrap):
    diffs, effect = effect_from_probabilities(scores)
    base = neutral_scores[ids]
    labels = scores[0].argmax(-1)
    m, p = labels
    pop = np.concatenate(groups)
    np.testing.assert_array_equal(np.sort(pop), np.arange(len(ids)))
    ci = paired_ci(effect, groups, bootstrap)
    top = base.argmax(-1)
    summary = dict(roots=len(ids), mean_paired_contrast=float(effect.mean()), ci95=ci,
                   mean_candidate=float(diffs[0].mean()), mean_random=diffs[1:].mean(1).tolist(),
                   baseline_plane=int((top == 0).sum()), baseline_ship=int((top == 8).sum()),
                   median_target_probability_sum=float(np.median(base[:,0]+base[:,8])),
                   positive_roots=int((effect > 0).sum()), changed_top1=int((m!=p).sum()),
                   plane_to_ship=int(((m==0)&(p==8)).sum()), ship_to_plane=int(((m==8)&(p==0)).sum()))
    if len(groups) == 2:
        summary["descriptive_stratum_mean_plane_ship_order"] = [float(effect[g].mean()) for g in groups]
        summary["replicated_positive_interval"] = ci[0] > 0
    rows = []
    for pos, root in enumerate(ids):
        stratum = ("plane" if pos < 32 else "ship") if len(groups)==2 else "none"
        rows.append([int(root), stratum, int(top[pos]), int(m[pos]), int(p[pos]),
                     *diffs[:,pos].tolist(), float(effect[pos])])
    return summary, rows


def audit_archive(archive, manifest, plan):
    for key, path in (("protocol_sha256", HERE/"protocol.json"), ("generator_sha256", HERE/"replicate.py"),
                      ("archive_sha256", archive), ("selection_lock_sha256", HERE/"selection_lock.json"),
                      ("weights", DATA/"diffusion_pytorch_model.safetensors"), ("selection_weights", OLD_B/"cnn.pt"),
                      ("evaluator_weights", OLD/"评价器/cifar10_resnet56-187c023a.pt")):
        if digest(path) != manifest[key]:
            raise ValueError(f"Source hash mismatch: {key}")
    for key, expected in manifest["inputs"].items():
        if digest(CIFAR/key) != expected:
            raise ValueError(f"Dependency hash mismatch: {key}")
    assert manifest["weights"] == WEIGHTS and manifest["evaluator_weights"] == SCORER_HASH
    assert manifest["window"] == list(WINDOW) and manifest["variance"] == "fixed_small" and manifest["dose"] == 1
    assert manifest["steps"] == list(range(980,-1,-20)) and manifest["paired_suffix"]
    roots, origin, suffix = group_seeds(plan)
    with np.load(archive) as f:
        for key, arr in (("roots",roots), ("origin",origin), ("suffix",suffix)):
            np.testing.assert_array_equal(f[key], arr)
        neutral = f["neutral"]
        screening = old_probs(neutral)
        np.testing.assert_allclose(f["selection_probs"], screening, rtol=1e-6, atol=1e-7)
        selected, unselected = cohorts(screening)
        ids = np.union1d(selected, unselected)
        lock = json.loads((HERE/"selection_lock.json").read_text())
        assert lock["protocol"] == manifest["protocol_sha256"] and lock["stored_before_direction_or_edit"]
        for key, arr in (("selected", selected), ("unselected",unselected), ("union",ids)):
            np.testing.assert_array_equal(f[key], arr)
            if key != "union":
                np.testing.assert_array_equal(lock[key], arr)
        np.testing.assert_array_equal(lock["origin_seed_selected"], origin[selected])
        np.testing.assert_array_equal(neutral[ids], f["zero"])
        np.testing.assert_array_equal(f["vectors"], train_directions()[0])
        imgs = f["edited"]
        assert imgs.shape == (4,2,len(ids),3,32,32)
    gens = streams(suffix[ids])
    trace = []
    for t in range(480,-1,-20):
        if t > 0:
            for g in gens:
                torch.randn((1,3,32,32), generator=g)
        trace.append(rng_hash(gens))
    if trace != manifest["trace"]:
        raise ValueError("Suffix RNG trace mismatch")
    return ids, selected, unselected, neutral, imgs


def analyze(verify):
    torch.set_num_threads(2)
    plan = json.loads((HERE/"protocol.json").read_text())
    manifest = json.loads((HERE/"run.json").read_text())
    ids, selected, unselected, neutral, imgs = audit_archive(HERE/"trajectories.npz", manifest, plan)
    base = predict_proba(neutral)
    p = predict_proba(imgs.reshape(-1,3,32,32)).reshape(4,2,len(ids),10)
    bs = plan["bootstrap"]
    metrics, lines = {}, []
    for key, index, groups in [
        ("enriched_primary", selected, [np.arange(32), np.arange(32,64)]),
        ("unselected_secondary", unselected, [np.arange(64)])]:
        summary, rows = root_results(index,base,p[:,:,np.searchsorted(ids,index)],groups,bs)
        metrics[key] = summary
        lines.extend([[key,*row] for row in rows])
    metrics.update(pool_size=len(neutral), distinct_edited_roots=len(ids),
                   overlap_between_cohorts=len(np.intersect1d(selected,unselected)),
                   generated_edited_endpoints=int(np.prod(imgs.shape[:3])), bootstrap_unit="root",
                   pool_baseline_plane=int((base.argmax(1)==0).sum()),pool_baseline_ship=int((base.argmax(1)==8).sum()))
    csv_out = io.StringIO()
    writer = csv.writer(csv_out, lineterminator="\n")
    writer.writerow(["cohort","pool_id","screen_stratum","neutral_top1","negative_top1","positive_top1",
                     "candidate","random871","random872","random873","paired_contrast"])
    writer.writerows(lines)
    tables = {"metrics.json":json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
              "per_root.csv":csv_out.getvalue()}
    probs = HERE/"classifier_scores.npz"
    if verify:
        with np.load(probs) as frozen:
            np.testing.assert_array_equal(frozen["union"], ids)
            np.testing.assert_allclose(frozen["neutral"], base, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(frozen["edited"], p, rtol=1e-6, atol=1e-7)
        for name, contents in tables.items():
            if (HERE/name).read_text() != contents:
                raise ValueError(f"Recomputed table differs: {name}")
    else:
        np.savez_compressed(probs, neutral=base, edited=p, union=ids)
        for name, contents in tables.items():
            (HERE/name).write_text(contents)
    print(tables["metrics.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="re-score images and verify without writing")
    analyze(parser.parse_args().verify)
