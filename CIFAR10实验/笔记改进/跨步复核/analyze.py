"""Fit frozen source/target probes and analyze paired, stratified test outcomes."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE))
from extract import SEEDS

SETS = ("original", "holdout")
METHODS = ("direct", "center_fixed", "target_fixed", "center_matched", "target_matched")
NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
TRAIN = 4000


class Probe:
    def __init__(self, features, y):
        self.pca = PCA(n_components=64, svd_solver="randomized", random_state=42).fit(features[:TRAIN])
        train = self.pca.transform(features)[:TRAIN]
        self.scale = StandardScaler().fit(train)
        self.clf = LogisticRegression(C=.1, max_iter=500).fit(self.scale.transform(train), y[:TRAIN])

    def transform(self, features):
        return self.scale.transform(self.pca.transform(features))

    def score(self, z):
        return self.clf.decision_function(z)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_scores(folder, out):
    with (np.load(BASE / "results/split.npz") as split,
          np.load(BASE / "results/ddpm_100.npz") as s,
          np.load(BASE / "results/ddpm_0.npz") as t):
        y_old, id_old = split["y"], split["ids"]
        np.testing.assert_array_equal(s["ids"], id_old)
        np.testing.assert_array_equal(t["ids"], id_old)
        source = Probe(s["up"], y_old)
        target_raw = t["up"]
        target = Probe(target_raw, y_old)
    old_target_z = source.transform(target_raw)
    intercept = old_target_z[:TRAIN].mean(0)
    regression = {}
    tags = ["up_100_0", "up_0_centered", "up_0_0"]
    with np.load(BASE / "跨时间步分析/cross_predictions.npz") as ref:
        np.testing.assert_array_equal(ref["ids"], id_old[5000:])
        ref_predictions = [ref[key] for key in tags]
        old_scores = (source.score(old_target_z[5000:]), source.score(old_target_z[5000:] - intercept),
                      target.score(target.transform(target_raw)[5000:]))
        for key, score, expected in zip(tags, old_scores, ref_predictions, strict=True):
            np.testing.assert_array_equal(score.argmax(1), expected)
            regression[key + "_from_archive"] = True
    all_scores = []
    ids, labels = None, None
    for seed in SEEDS:
        with np.load(folder / f"up_0_{seed}.npz") as saved:
            raw, y, image_ids = saved["up"], saved["y"], saved["ids"]
        np.testing.assert_array_equal(image_ids[:7000], id_old)
        np.testing.assert_array_equal(y[:7000], y_old)
        if ids is None:
            ids, labels = image_ids[5000:].reshape(2, 2000), y[5000:].reshape(2, 2000)
        np.testing.assert_array_equal(ids.ravel(), image_ids[5000:])
        np.testing.assert_array_equal(labels.ravel(), y[5000:])
        z = source.transform(raw)
        target_matched = Probe(raw, y)
        scores = np.stack([source.score(z[5000:]), source.score(z[5000:] - intercept),
                           target.score(target.transform(raw)[5000:]),
                           source.score(z[5000:] - z[:TRAIN].mean(0)),
                           target_matched.score(target_matched.transform(raw)[5000:])])
        if not np.isfinite(scores).all():
            raise ValueError("Unexpected nonfinite score")
        if seed == 43:
            for key, score, expected in zip(tags, scores[:3, :2000], ref_predictions, strict=True):
                fraction = float((score.argmax(1) == expected).mean())
                regression[key + "_fresh_feature_prediction_agreement"] = fraction
            regression["max_abs_feature_error_seed43"] = float(np.abs(raw[:7000]-target_raw).max())
        all_scores.append(scores.reshape(len(METHODS), 2, 2000, 10))
    np.savez_compressed(out / "scores.npz", scores=np.stack(all_scores), ids=ids, y=labels,
                        seed=SEEDS, methods=METHODS, cohorts=SETS)
    (out / "regression.json").write_text(json.dumps(regression, indent=2)+"\n")


def margins(scores, y):
    # The last dimension holds ten class scores, in ascending label order.
    own = np.take_along_axis(scores, np.broadcast_to(y[..., None], scores.shape[:-1] + (1,)), axis=-1)[..., 0]
    other = np.where(np.eye(10, dtype=bool)[y], -np.inf, scores).max(axis=-1)
    return own - other


def macro_from_counts(counts):
    diag = counts.diagonal(axis1=-2, axis2=-1)
    den = counts.sum(-1) + counts.sum(-2)
    return (2*diag / np.maximum(den, 1)).mean(axis=-1)


def macro_boot_interval(aa, bb, y, idx):
    # Compare each seed's macro-F1. Resample the same image indices across all seeds.
    num_seeds = len(aa)
    deltas = []
    for start in range(0, len(idx), 50):
        sampled = idx[start:start+50]
        offset = np.arange(len(sampled))[:, None] * 100
        vals = []
        for predictions in (aa, bb):
            f1s = []
            for p in predictions:
                codes = (10*y+p)[sampled]+offset
                conf = np.bincount(codes.ravel(), minlength=len(sampled)*100).reshape(-1, 10, 10)
                f1s.append(macro_from_counts(conf))
            vals.append(np.sum(f1s, axis=0) / num_seeds)
        deltas.append(vals[1] - vals[0])
    return np.quantile(np.concatenate(deltas), [.025, .975])


def statistics(archive):
    metrics, changes, differences = [], [], []
    with np.load(archive) as inp:
        np.testing.assert_array_equal(inp["seed"], SEEDS)
        np.testing.assert_array_equal(inp["methods"], METHODS)
        np.testing.assert_array_equal(inp["cohorts"], SETS)
        scores, labels = inp["scores"], inp["y"]
    pred = scores.argmax(-1)
    np.testing.assert_equal(pred.shape, (3, 5, 2, 2000))
    for ci, cohort in enumerate(SETS):
        y = labels[ci]
        np.testing.assert_array_equal(np.bincount(y, minlength=10), [200]*10)
        rng = np.random.default_rng(83)
        by_cls = [rng.choice(np.flatnonzero(y == c), size=(3000, 200)) for c in range(10)]
        groups = [("all", np.arange(len(y)), np.concatenate(by_cls, axis=1))]
        groups += [(NAMES[c], np.flatnonzero(y == c), by_cls[c]) for c in range(10)]
        for seed_indices, seed_label in [([0],"43"), ([1],"144"), ([2],"145"), ([1,2],"144+145")]:
            for mi, method in enumerate(METHODS):
                ps = pred[seed_indices, mi, ci]
                metrics.append(dict(cohort=cohort, noise=seed_label, method=method,
                    n_images=len(y), n_noise=len(ps), accuracy=float((ps == y).mean()),
                    macro_f1=float(np.mean([f1_score(y, p, average="macro") for p in ps]))))
            a, b = pred[seed_indices, 0, ci], pred[seed_indices, 1, ci]
            ma, mb = [margins(scores[seed_indices, m, ci], y) for m in (0,1)]
            correct_a, correct_b = a == y, b == y
            diff = correct_b.astype(float) - correct_a
            for name, ii, idx in groups:
                vals = diff.mean(0)[idx].mean(1)
                lo, hi = np.quantile(vals, [.025, .975])
                nobs = len(ii) * len(seed_indices)
                changes.append(dict(cohort=cohort, noise=seed_label, group=name, n_images=len(ii), n_observations=nobs,
                    direct=float(correct_a[:, ii].mean()), centered=float(correct_b[:, ii].mean()),
                    delta=float(diff[:, ii].mean()), lo95=float(lo), hi95=float(hi),
                    gained=int((diff[:, ii] == 1).sum()), lost=int((diff[:, ii] == -1).sum()),
                    mean_margin_direct=float(ma[:,ii].mean()), mean_margin_centered=float(mb[:,ii].mean())))
            idx = groups[0][2]
            for mi in (1,2,3,4):
                other = pred[seed_indices,mi,ci]
                paired = ((other == y).astype(float) - correct_a).mean(0)
                lo, hi = np.quantile(paired[idx].mean(1), [.025,.975])
                f1 = np.mean([f1_score(y,p,average="macro") for p in other]) - np.mean([f1_score(y,p,average="macro") for p in a])
                low_f1, high_f1 = macro_boot_interval(a, other, y, idx)
                differences.append(dict(cohort=cohort, noise=seed_label, method_vs_direct=METHODS[mi],
                    accuracy_delta=float(paired.mean()), lo95=float(lo), hi95=float(hi), macro_f1_delta=float(f1),
                    macro_f1_lo95=float(low_f1), macro_f1_hi95=float(high_f1)))
    return {"metrics.csv":metrics, "class_changes.csv":changes, "paired.csv":differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=2):
        make_scores(args.features, args.out)
        for name, rows in statistics(args.out / "scores.npz").items():
            write_csv(args.out / name, rows)
    print("Analyzed 2 cohorts, 3 noise seeds and 5 pipelines.")


if __name__ == "__main__":
    main()
