"""Compare archived trained features with matched random weights and permuted labels."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from evaluate import mlp_probe, predict
from features import SIZES

N, V, M = SIZES
TEST = N + V
SHUFFLES = (801, 802, 803, 804, 805)
PRETRAINED = "pretrained_up_100"
PIXELS = "pixels_100"
RANDOM = ("random_701", "random_702", "random_703")
SHUFFLED = tuple(f"shuffle_{s}" for s in SHUFFLES)
ORDER = (PRETRAINED, PIXELS, *RANDOM, *SHUFFLED)
PAIRS = tuple((PRETRAINED, key) for key in (PIXELS, *RANDOM, *SHUFFLED))
N_BOOT = 3000


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_rows(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checked_inputs():
    meta = json.loads((HERE / "random_features.json").read_text())
    for rel, digest in meta["inputs_sha256"].items():
        if hash_file(BASE / rel) != digest:
            raise ValueError(f"Source mismatch: {rel}")
    if hash_file(HERE / "random64.npz") != meta["output_sha256"]:
        raise ValueError("Unexpected random feature archive")
    with (np.load(BASE / "results/split.npz") as split,
          np.load(BASE / "results/features64.npz") as orig,
          np.load(HERE / "random64.npz") as random):
        ids, y = split["ids"], split["y"]
        np.testing.assert_array_equal(split["sizes"], SIZES)
        for archive in (orig, random):
            np.testing.assert_array_equal(archive["ids"], ids)
            np.testing.assert_array_equal(archive["y"], y)
        features = {PRETRAINED: orig["up_100"], PIXELS: orig[PIXELS],
                    **{k: random[k] for k in RANDOM}}
    for z in features.values():
        if z.shape != (sum(SIZES), 64) or not np.isfinite(z).all():
            raise ValueError("Invalid 64D features")
        np.testing.assert_allclose(z[:N].mean(0), 0, atol=1e-5)
        np.testing.assert_allclose(z[:N].std(0), 1, atol=1e-4)
    with np.load(BASE / "results/predictions.npz") as ref:
        np.testing.assert_array_equal(ref["ids"], ids[TEST:])
        np.testing.assert_array_equal(ref["y"], y[TEST:])
        reference = {PRETRAINED: ref["up_100"], PIXELS: ref[PIXELS]}
    return ids, y, features, reference


def summaries(guesses, y, epochs):
    scores = [dict(name=k, best_epoch=int(epochs[k]), test_n=len(y),
                   correct=int((guesses[k] == y).sum()),
                   accuracy=accuracy_score(y, guesses[k]),
                   macro_f1=f1_score(y, guesses[k], average="macro"))
              for k in ORDER]
    idx = np.random.default_rng(42).integers(0, len(y), (N_BOOT, len(y)))
    pairs = []
    for first, second in PAIRS:
        a = guesses[first] == y
        b = guesses[second] == y
        delta = a.astype("int8") - b
        lo, hi = np.quantile(delta[idx].mean(1), [0.025, 0.975])
        pairs.append(dict(first=first, second=second, delta=delta.mean(), lo95=lo, hi95=hi))
    return scores, pairs


def row_strings(rows):
    return [{k: str(v) for k, v in row.items()} for row in rows]


def fit_labels(y, shuffle_seed=None):
    """Retain true validation labels for identical early stopping, exclude test labels."""
    labels = y[:TEST].copy()
    if shuffle_seed is not None:
        labels[:N] = np.random.default_rng(shuffle_seed).permutation(y[:N])
        np.testing.assert_array_equal(np.bincount(labels[:N]), np.bincount(y[:N]))
    return labels


def main(verify):
    ids, y, features, reference = checked_inputs()
    if verify:
        info = json.loads((HERE / "probes.json").read_text())
        for rel, digest in info["sha256"].items():
            if hash_file(BASE / rel) != digest:
                raise ValueError(f"Source or output mismatch: {rel}")
        with np.load(HERE / "predictions.npz") as d:
            np.testing.assert_array_equal(d["ids"], ids[TEST:])
            np.testing.assert_array_equal(d["y"], y[TEST:])
            guesses = {k: d[k] for k in ORDER}
            epochs = {k: int(d["best_epochs"][i]) for i, k in enumerate(ORDER)}
    else:
        guesses, epochs = {}, {}
        for key in ORDER:
            shuffle_seed = int(key.split("_")[1]) if key in SHUFFLED else None
            labels = fit_labels(y, shuffle_seed)
            source = PRETRAINED if key in SHUFFLED else key
            net, epoch = mlp_probe(features[source], labels)
            guesses[key], epochs[key] = predict(net, features[source][TEST:]), epoch
            print(f"{key} {accuracy_score(y[TEST:], guesses[key]):.4f} epoch {epoch}", flush=True)
    for k, expected in reference.items():
        np.testing.assert_array_equal(guesses[k], expected)
    scores, pairs = summaries(guesses, y[TEST:], epochs)
    tables = {"metrics.csv": scores, "paired_intervals.csv": pairs}
    if verify:
        for name, rows in tables.items():
            with (HERE / name).open() as f:
                if list(csv.DictReader(f)) != row_strings(rows):
                    raise ValueError(f"Results mismatch in {name}")
        print(f"Verified {len(scores)} score rows, {len(pairs)} paired intervals and 2 original predictors.")
    else:
        np.savez(HERE / "predictions.npz", ids=ids[TEST:], y=y[TEST:], **guesses,
                 best_epochs=[epochs[k] for k in ORDER])
        for name, rows in tables.items():
            write_rows(name, rows)
        paths = (BASE / "evaluate.py", BASE / "features.py", BASE / "results/predictions.npz",
                 BASE / "results/features64.npz", HERE / "random_features.json",
                 Path(__file__).resolve(), HERE / "predictions.npz",
                 *(HERE / name for name in tables))
        info = dict(sha256={str(p.relative_to(BASE)): hash_file(p) for p in paths},
                    train_n=N, validation_n=V, test_n=M, bootstrap_seed=42,
                    bootstrap_repetitions=N_BOOT, initialization_and_PCA_seed=42,
                    shuffle_seeds=SHUFFLES, best_epoch_names=ORDER)
        (HERE / "probes.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check archived predictions and tables.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        torch.set_num_threads(1)
        main(args.verify)
