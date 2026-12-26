"""Check saved predictions and quantify local class agreement before/after projection."""
import csv

import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

from evaluate import MAIN, TEST, save_table
from features import OUT, SEED, SIZES, TIMES


def same_class_rate(z, y):
    # Calling kneighbors without X excludes each sample from its own neighbors.
    indices = NearestNeighbors(n_neighbors=15, algorithm="brute").fit(z).kneighbors(return_distance=False)
    return float((y[indices] == y[:, None]).mean())


def main():
    data = np.load(OUT / "features64.npz")
    pred = np.load(OUT / "predictions.npz")
    proj = np.load(OUT / "projections.npz")
    y = data["y"][TEST:]
    for saved in (pred, proj):
        np.testing.assert_array_equal(saved["y"], y)
        np.testing.assert_array_equal(saved["ids"], data["ids"][TEST:])
    assert len(np.unique(data["ids"])) == sum(SIZES)
    assert max(data["ids"][:TEST]) < 50000 <= min(data["ids"][TEST:])
    assert (np.bincount(y) == 200).all()
    with (OUT / "metrics.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 22
    for row in scores:
        key = row["name"]
        np.testing.assert_allclose(data[key][:SIZES[0]].mean(0), 0, atol=1e-5)
        np.testing.assert_allclose(data[key][:SIZES[0]].std(0), 1, atol=1e-4)
        for model, suffix in [("linear", "_linear"), ("mlp", "")]:
            guess = pred[key + suffix]
            assert np.isclose((guess == y).mean(), float(row[model + "_acc"]))
            assert np.isclose(f1_score(y, guess, average="macro"), float(row[model + "_f1"]))
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(y), (3000, len(y)))
    rows = []
    for a, b in [("up_100", "pixels_100"), ("up_100", "up_0"), ("up_100", "mid_100"),
                 ("mid_100", "pixels_100"), ("up_900", "pixels_900")]:
        delta = (pred[a] == y).astype(float) - (pred[b] == y)
        lo, hi = np.quantile(delta[indices].mean(1), [.025, .975])
        rows.append(dict(first=a, second=b, difference=delta.mean(), lower95=lo, upper95=hi))
    save_table("paired_bootstrap.csv", rows)
    rates = []
    for name in (*MAIN, *(f"mid_{t}" for t in sorted(TIMES) if t != 100)):
        inputs = {"original64": data[name][TEST:]}
        for method in ["umap_2", "umap_3", "tsne_2", "tsne_3"]:
            key = f"{method}_{name}"
            if name in MAIN or method == "umap_2":
                assert proj[key].shape == (len(y), int(method[-1]))
                inputs[method] = proj[key]
        for space, z in inputs.items():
            assert np.isfinite(z).all()
            rates.append(dict(name=name, space=space, agreement15=same_class_rate(z, y)))
    save_table("neighbors.csv", rates)
    print("Verified 44 probes and 16 embeddings on the same 2000 test images.")


if __name__ == "__main__":
    main()
