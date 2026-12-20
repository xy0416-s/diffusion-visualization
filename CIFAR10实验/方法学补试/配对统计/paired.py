"""Paired image and root-level sensitivity experiment on archived A/B predictions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORK = ROOT / "采样器复核/分叉与采样"
NOISE = ROOT / "噪声种子复核"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def counts(labels, classes):
    n, m = labels.shape
    if m < 2 or n < 2 or np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError("Invalid labels, branch count, or number of roots")
    bins = (labels[..., None] == np.arange(classes)).sum(1)
    return bins / m, (bins * (bins - 1)).sum(1) / (m * (m - 1))


def root_stats(prob, within, weights):
    """weights indexes original roots; eliminate self-pairs at all multiplicities."""
    n = weights.sum(1)
    squares = weights**2
    denom = n**2 - squares.sum(1)
    if np.any(denom <= 0):
        raise ValueError("At least two distinct roots are needed for cross-root chance")
    pooled = weights @ prob
    within_mean = (weights @ within) / n
    chance = ((pooled**2).sum(1) - squares @ (prob**2).sum(1)) / denom
    return within_mean, chance, within_mean - chance


def strat_draw(values, y, reps, rng):
    """One value vector per image across fixed seeds. Keep class weights fixed."""
    means = np.zeros(reps)
    for cl in np.unique(y):
        v = values[y == cl]
        means += v[rng.integers(len(v), size=(reps, len(v)))].sum(1) / len(y)
    return means


def ci(x):
    low, high = np.quantile(x, [.025, .975])
    return dict(low95=float(low), high95=float(high))


def readout(cfg):
    with np.load(NOISE / "predictions.npz") as f, np.load(ROOT / "results/split.npz") as s:
        ids, y, seeds = f["ids"], f["y"], f["seeds"]
        n = cfg["images"]
        np.testing.assert_array_equal(ids, s["ids"][-n:])
        np.testing.assert_array_equal(y, s["y"][-n:])
        np.testing.assert_equal(len(np.unique(ids)), n)
        np.testing.assert_array_equal(seeds, cfg["seeds"])
        np.testing.assert_array_equal(np.bincount(y), [cfg["class_size"]] * cfg["classes"])
        up, px = f["up"], f["pixels"]
        for arr in (up, px):
            np.testing.assert_equal(arr.shape, (len(seeds), n))
            if not np.isin(arr, np.arange(cfg["classes"])).all():
                raise ValueError("Unexpected class")
    diff = ((up == y).astype(np.int8) - (px == y)).T
    row = diff.mean(1)
    rng = np.random.default_rng(cfg["seed"])
    by_image = strat_draw(row, y, cfg["reps"], rng)
    # Deliberately invalid reference treats each image/seed pair as a distinct unit.
    hist = np.bincount((diff.ravel() + 1).astype(int), minlength=3)
    naive_n = n * len(seeds)
    naive = rng.multinomial(naive_n, hist / naive_n, cfg["reps"]) @ np.array([-1, 0, 1]) / naive_n
    ref = json.loads((NOISE / "summary.json").read_text())
    np.testing.assert_allclose(row.mean(), ref["mean_delta"])
    rows = [dict(kind="class_balanced_image_bootstrap", units=n,
                 delta=float(row.mean()), **ci(by_image)), dict(kind="archived_image_bootstrap",
                 units=n, delta=ref["mean_delta"], low95=ref["paired_ci"][0], high95=ref["paired_ci"][1]),
            dict(kind="invalid_independent_image_seed_pairs_diagnostic", units=naive_n,
                 delta=float(diff.mean()), **ci(naive))]
    per_class = [dict(label=int(c), images=int((y == c).sum()),
                      delta=float(row[y == c].mean())) for c in np.unique(y)]
    return rows, per_class


def holm(p):
    idx = np.argsort(p)
    out = np.zeros(len(idx))
    out[idx] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[idx] * np.arange(len(p), 0, -1)))
    return out


def permutation_p(labels, reps, rng):
    """labels has method, time, root and branch axes. Keep each column's margins."""
    methods, times, n, m = labels.shape
    pairs = np.triu_indices(m, 1)
    def total(z):
        return np.sum(z[..., pairs[0]] == z[..., pairs[1]], axis=(-2, -1))
    observed = total(labels)
    hits = np.ones((methods, times), dtype=int)
    for _ in range(reps):
        perm = np.stack([np.arange(n), *(rng.permutation(n) for _ in range(m - 1))], axis=1)
        hits += total(labels[:, :, perm, np.arange(m)]) >= observed
    return hits / (1 + reps)


def forks(cfg):
    with np.load(FORK / "scores.npz") as z, np.load(FORK / "branches.npz") as b:
        raw = z["small50_branch_scores"]
        np.testing.assert_equal(raw.shape, (3, 4, cfg["roots"], cfg["branches"], 10))
        np.testing.assert_array_equal(b["times"], cfg["times"])
        np.testing.assert_array_equal(b["roots"], np.arange(cfg["roots"]))
        np.testing.assert_equal(len(np.unique(z["root_seed"])), cfg["roots"])
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite classifier output")
        labels = raw.argmax(-1)
    with (FORK / "branch_contrasts.csv").open() as f:
        hist = {r["method"]:r for r in csv.DictReader(f) if r["setting"] == "small50"}
    p = permutation_p(labels, cfg["permutation_reps"], np.random.default_rng(cfg["permutation_seed"]))
    n = cfg["roots"]
    rng = np.random.default_rng(cfg["seed"])
    weights = np.concatenate([np.ones((1, n)), rng.multinomial(n, np.full(n, 1/n), cfg["reps"])])
    curves, contrasts = [], []
    for method_i, method in enumerate(cfg["methods"]):
        stats = []
        plug = []
        adj = holm(p[method_i]) if method == cfg["primary"] else [None]*len(cfg["times"])
        for ti, t in enumerate(cfg["times"]):
            prob, within = counts(labels[method_i, ti], 10)
            same, chance, excess = root_stats(prob, within, weights)
            stats.append(excess)
            plug.append(within.mean() - (prob.mean(0)**2).sum())
            curves.append(dict(method=method, t=t, roots=n, within=float(same[0]),
                               cross_root_chance=float(chance[0]), excess=float(excess[0]), **ci(excess[1:]),
                               plugin_chance=float((prob.mean(0)**2).sum()), permutation_p=float(p[method_i, ti]),
                               holm_p_primary=adj[ti]))
        delta = stats[-1] - stats[0]
        archived = hist[method]
        np.testing.assert_allclose(plug[-1] - plug[0], float(archived["delta_excess"]))
        contrasts.append(dict(method=method, late=cfg["times"][-1], early=cfg["times"][0],
                              cross_root_delta=float(delta[0]), **ci(delta[1:]),
                              archived_plugin_delta=float(archived["delta_excess"]),
                              archived_low95=float(archived["low95"]), archived_high95=float(archived["high95"])))
    return curves, contrasts


def csv_text(rows):
    dest = io.StringIO()
    writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return dest.getvalue()


def run(verify):
    cfg = json.loads((HERE / "protocol.json").read_text())
    a, classes = readout(cfg["a"])
    b, contrast = forks(cfg["b"])
    used = [NOISE / "predictions.npz", NOISE / "summary.json", ROOT / "results/split.npz",
            FORK / "scores.npz", FORK / "branches.npz", FORK / "branch_contrasts.csv"]
    manifest = dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in used},
                    protocol_sha256=digest(HERE / "protocol.json"), numeric_scope="archived prediction reanalysis")
    outputs = {"readout.csv": csv_text(a), "readout_by_class.csv": csv_text(classes),
               "branching.csv": csv_text(b), "branch_contrast.csv": csv_text(contrast),
               "inputs.json": json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"}
    for name, data in outputs.items():
        path = HERE / name
        if verify:
            if path.read_bytes() != data.encode():
                raise ValueError(f"Different archived result: {name}")
        else:
            path.write_bytes(data.encode())
    print("Verified" if verify else "Computed", len(outputs), "outputs", a[0], contrast[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
