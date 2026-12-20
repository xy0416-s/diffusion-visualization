"""Cross-time generalization using only the original frozen DDPM's cached outputs."""
import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "results"
STEPS = (0, 100, 300, 600, 900)
LAYERS = {"down": "下采样层", "mid": "中间层", "up": "上采样层"}
REF = 100


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze():
    with np.load(CACHE / "split.npz") as split:
        ids, y = split["ids"], split["y"]
        n, v, m = map(int, split["sizes"])
    start = n + v
    assert (n, v, m) == (4000, 1000, 2000) and len(np.unique(ids)) == n + v + m
    truth = y[start:]
    assert (np.bincount(truth) == 200).all()
    with np.load(CACHE / "predictions.npz") as old:
        np.testing.assert_array_equal(old["ids"], ids[start:])
        np.testing.assert_array_equal(old["y"], truth)
        original = {(l, t): old[f"{l}_{t}_linear"] for l in LAYERS for t in STEPS}
    rng = np.random.default_rng(42)
    resample = rng.integers(0, m, (3000, m), dtype=np.int32)
    rows, intervals = [], []
    archive = dict(ids=ids[start:], y=truth)
    for layer in LAYERS:
        x = {}
        for t in STEPS:
            with np.load(CACHE / f"ddpm_{t}.npz") as cache:
                np.testing.assert_array_equal(cache["ids"], ids)
                x[t] = cache[layer]
                assert x[t].shape == (n + v + m, 1024) and np.isfinite(x[t]).all()
        for source in STEPS:
            pca = PCA(64, svd_solver="randomized", random_state=42).fit(x[source][:n])
            train = pca.transform(x[source])[:n]
            scale = StandardScaler().fit(train)
            probe = LogisticRegression(C=.1, max_iter=500).fit(scale.transform(train), y[:n])
            for target in STEPS:
                # Always express target features in the source basis. Only the optional
                # mean-shift diagnostic uses unlabeled target-time training images.
                raw = pca.transform(x[target])
                z = scale.transform(raw[start:])
                scores = probe.decision_function(z)
                guess = scores.argmax(1)
                if source == target:
                    np.testing.assert_array_equal(guess, original[layer, target])
                shifted = z - scale.transform(raw[:n]).mean(0)
                centered = probe.predict(shifted)
                acc = (guess == truth).mean()
                rows.append(dict(layer=layer, train_t=source, test_t=target,
                                 accuracy=acc, macro_f1=f1_score(truth, guess, average="macro"),
                                 recentered_accuracy=(centered == truth).mean()))
                archive[f"{layer}_{source}_{target}"] = guess
                if source == REF:
                    archive[f"{layer}_{target}_scores"] = scores
                    archive[f"{layer}_{target}_centered"] = centered
                    for label, a, b in [
                        ("refit_minus_frozen", original[layer, target], guess),
                        ("recentered_minus_frozen", centered, guess),
                    ]:
                        diff = (a == truth).astype(float) - (b == truth)
                        lo, hi = np.quantile(diff[resample].mean(1), [.025, .975])
                        intervals.append(dict(layer=layer, train_t=source, test_t=target,
                                              comparison=label, delta=diff.mean(), low95=lo, high95=hi))
                    print(layer, source, target, acc, (centered == truth).mean(),
                          (original[layer, target] == truth).mean())
    assert len(rows) == 75 and len(intervals) == 30
    save("cross_time.csv", rows)
    save("paired_intervals.csv", intervals)
    np.savez_compressed(HERE / "cross_predictions.npz", **archive)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        analyze()
