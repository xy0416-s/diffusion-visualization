"""Class agreement after forks with root-clustered intervals and an empirical chance rate."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from evaluator import HERE, OUT, evaluate_images, load_evaluators
from generate import B, N, TIMES, digest, streams

PAIRS = np.triu_indices(B, 1)
Q = (.025, .975)
EVALUATORS = ("cnn", "hog_svm")


def stats(labels, sampled):
    # A 4-branch state contributes six related pairs, always kept together.
    per_root = (labels[:, PAIRS[0]] == labels[:, PAIRS[1]]).mean(1)
    hist = (labels[:, :, None] == np.arange(10)).mean(1)
    freq = hist.mean(0)
    chance = np.square(freq).sum()
    chance_bs = np.square(hist[sampled].mean(1)).sum(1)
    agreement_bs = per_root[sampled].mean(1)
    excess_bs = agreement_bs - chance_bs
    # Alternative baseline samples two different root identities.
    distinct_chance = (np.square(hist.sum(0)).sum() - np.square(hist).sum())/(N*(N-1))
    return (dict(agreement=per_root.mean(), agreement_lo=np.quantile(agreement_bs, Q[0]),
                 agreement_hi=np.quantile(agreement_bs, Q[1]), chance=chance,
                 distinct_root_chance=distinct_chance,
                 excess=per_root.mean()-chance, excess_lo=np.quantile(excess_bs, Q[0]),
                 excess_hi=np.quantile(excess_bs, Q[1])), excess_bs, freq)


def valid_paths(folder):
    meta = json.loads((folder / "sampling.json").read_text())
    if digest(folder / "paths.npz") != meta["paths_sha256"]:
        raise ValueError("Path archive has changed")
    for name in ("固定方案.md", "generate.py"):
        if digest(HERE / name) != meta["sources"][name]:
            raise ValueError("Sampling protocol or source has changed")
    with np.load(folder / "paths.npz") as a:
        initial, roots, seeds = a["initial"], a["roots"], a["root_seed"]
        np.testing.assert_array_equal(roots, np.arange(N))
        np.testing.assert_array_equal(a["times"], TIMES)
        np.testing.assert_array_equal(a["steps"], np.arange(980, -1, -20))
        np.testing.assert_array_equal(seeds, 813000 + np.arange(N))
        gens = streams(seeds)
        np.testing.assert_array_equal(initial, torch.stack([torch.randn((3, 32, 32), generator=g) for g in gens]))
        fork_seeds = a["branch_seed"]
        np.testing.assert_array_equal(fork_seeds, np.stack([(824000 + 1000*i + np.arange(N*B)).reshape(N,B)
                                                            for i in range(4)]))
        all_seeds = np.concatenate([seeds.ravel(), fork_seeds.ravel()])
        if np.unique(all_seeds).size != all_seeds.size:
            raise ValueError("Reused trajectory RNG stream")
        first, final, states = a["first_step"], a["final"], a["states"]
        if final.shape != (4,N,B,3,32,32) or first.shape != final.shape or states.shape != (4,N,3,32,32):
            raise ValueError("Unexpected shape in archive")
        if not np.isfinite(first).all() or not np.isfinite(final).all() or not np.isfinite(states).all() or np.abs(final).max() > 1.001:
            raise ValueError("Invalid trajectory pixels")
        for a1, b1 in zip(*PAIRS):
            if (np.square(first[:,:,a1] - first[:,:,b1]).mean(axis=(-1,-2,-3)) == 0).any():
                raise ValueError("Identical first innovation in two branches")
    return final


def tables(final, scores):
    seed, samples = 9145, 3000
    idx = np.random.default_rng(seed).integers(N, size=(samples,N))
    cnn, svm = scores
    if cnn.shape != (4,N,B,10) or svm.shape != cnn.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid classifier outputs")
    np.testing.assert_allclose(cnn.sum(-1), 1, atol=2e-6)
    labels = np.stack((cnn.argmax(-1), svm.argmax(-1)))
    summary, freq, contrast = [], [], []
    boot, estimates = {}, {}
    for i,t in enumerate(TIMES):
        sq = np.square(final[i,:,PAIRS[0]] - final[i,:,PAIRS[1]])
        # Advanced indexing places the six pair entries first.
        per_root_rms = np.sqrt(sq.mean(axis=(2,3,4))).mean(axis=0)
        np.testing.assert_equal(per_root_rms.shape, (N,))
        pxlow, pxhigh = np.quantile(per_root_rms[idx].mean(1), Q)
        disagreement = (labels[0,i] != labels[1,i]).mean()
        for k,name in enumerate(EVALUATORS):
            metrics, boot[k,i], proportions = stats(labels[k,i], idx)
            estimates[k,i] = metrics["excess"]
            summary.append(dict(evaluator=name, split_t=t, remaining_steps=1+t//20, **metrics,
                                evaluator_disagreement=disagreement, branch_pixel_rms=per_root_rms.mean(),
                                rms_lo=pxlow, rms_hi=pxhigh))
            freq.extend(dict(evaluator=name,t=t,label=c,count=int(np.sum(labels[k,i] == c)),
                             frequency=float(p)) for c,p in enumerate(proportions))
    for k,name in enumerate(EVALUATORS):
        ci = np.quantile(boot[k,3]-boot[k,0], Q)
        contrast.append(dict(evaluator=name, low_t=60, high_t=800,
                             delta_excess=estimates[k,3] - estimates[k,0], ci_low=ci[0], ci_high=ci[1],
                             n_roots=N, draws=samples, seed=seed))
    return {"agreement.csv": summary, "primary_contrast.csv": contrast, "class_counts.csv": freq}


def as_csv(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def verify_real(folder):
    data = json.loads((folder/"evaluator.json").read_text())
    with np.load(folder/"real_test.npz") as saved, np.load(OUT/"split.npz") as split:
        np.testing.assert_array_equal(split["ids"][-2000:], saved["ids"])
        np.testing.assert_array_equal(split["y"][-2000:], saved["y"])
        for k, name in enumerate(("cnn_prob", "svm_score")):
            p = saved[name].argmax(1)
            np.testing.assert_equal((p == saved["y"]).mean(), data["real_test_accuracy"][k])
            np.testing.assert_equal(f1_score(saved["y"],p,average="macro"), data["real_test_macro_f1"][k])


def run(folder, verify):
    torch.set_num_threads(3)
    final = valid_paths(folder)
    verify_real(folder)
    models = load_evaluators(folder)
    out = evaluate_images(*models, final.reshape(-1,3,32,32))
    all_scores = [x.reshape(4,N,B,10) for x in out]
    path = folder/"scores.npz"
    if verify:
        with np.load(path) as saved:
            np.testing.assert_array_equal(all_scores[0], saved["cnn_prob"])
            np.testing.assert_array_equal(all_scores[1], saved["svm_score"])
    else:
        np.savez_compressed(path, cnn_prob=all_scores[0], svm_score=all_scores[1], times=TIMES, roots=np.arange(N))
    for filename, rows in tables(final, all_scores).items():
        if verify:
            if (folder/filename).read_bytes() != as_csv(rows):
                raise ValueError(f"Verification failed for {filename}")
        else:
            (folder/filename).write_bytes(as_csv(rows))
    print("Checked 48 independent roots, 768 fork outputs, both evaluators, and paired-root tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.dir, args.verify)
