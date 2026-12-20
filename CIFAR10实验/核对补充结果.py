"""Read-only verification of the extended baselines, noise repeats and class recall."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baselines import Autoencoder
from evaluate import mlp_probe, predict
from features import OUT, SEED, SIZES, dataset

ROOT = Path(__file__).resolve().parent
N, V, M = SIZES
TEST = N + V


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_baselines(x, y, ids, old):
    folder = ROOT / "延长训练对照"
    for name in ("AE", "VAE"):
        data = json.loads((folder / f"{name}.json").read_text())
        np.testing.assert_equal([data["seed"], data["cap"], data["patience"], data["min_delta"]],
                                [42, 125, 12, 0.0005])
        history = np.array(data["history"])
        np.testing.assert_equal(data["best_epoch"], int(history.argmin()) + 1)
        np.testing.assert_equal(data["best_val_mse"], history.min())
        np.testing.assert_equal(data["epochs"], len(history))
        anchor, last, stop = float("inf"), 0, False
        for epoch, mse in enumerate(history, 1):
            if mse < anchor - data["min_delta"]:
                anchor, last = mse, epoch
            stop = epoch - last >= data["patience"]
            if stop and epoch < len(history):
                raise ValueError(f"{name} continued past its stopping rule")
        if stop != data["early_stopped"] or (not stop and len(history) != data["cap"]):
            raise ValueError(f"{name} stopping rule mismatch")
        old_history = json.loads((OUT / f"{name}.json").read_text())["val_mse"]
        np.testing.assert_equal(np.abs(history[:len(old_history)] - old_history).max(),
                                data["max_abs_diff_first_25"])
        torch.set_num_threads(3)
        model = Autoencoder(name == "VAE").eval()
        model.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
        with torch.inference_mode():
            for group, ref in ((x[N:TEST], "best_val_mse"), (x[TEST:], "test_mse")):
                np.testing.assert_allclose((model(group)[0] - group).square().mean().item(), data[ref], atol=1e-7)
            z = torch.cat([model(batch)[1] for batch in x.split(256)]).numpy()
        with np.load(folder / f"{name}.npz") as archive:
            np.testing.assert_array_equal(archive["ids"], ids)
            np.testing.assert_array_equal(archive["y"], y)
            np.testing.assert_allclose(archive["z"], z, atol=1e-6, rtol=1e-5)
            z = np.ascontiguousarray(StandardScaler().fit(z[:N]).transform(z), dtype=np.float32)
            torch.set_num_threads(1)
            linear = LogisticRegression(C=0.1, max_iter=500).fit(z[:N], y[:N])
            net, epoch = mlp_probe(z[:TEST], y[:TEST])
            np.testing.assert_equal(epoch, data["probe_epoch"])
            for key, guess in (("linear", linear.predict(z[TEST:])), ("mlp", predict(net, z[TEST:]))):
                np.testing.assert_array_equal(guess, archive[key])
                np.testing.assert_equal((guess == y[TEST:]).mean(), data[f"{key}_accuracy"])
            delta = (archive["mlp"] == y[TEST:]).astype(np.int8) - (old[name] == y[TEST:])
            draws = np.random.default_rng(SEED).integers(0, M, size=(3000, M))
            np.testing.assert_allclose(delta.mean(), data["mlp_delta"], atol=1e-12)
            np.testing.assert_allclose(np.quantile(delta[draws].mean(1), [.025, .975]), data["mlp_delta_ci"])


def verify_noise(y, ids, old):
    folder = ROOT / "噪声种子复核"
    data = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "predictions.npz") as pred:
        np.testing.assert_array_equal(data["seeds"], [43, 44, 45])
        np.testing.assert_equal(data["archive_seed"], 43)
        np.testing.assert_equal(data["n_test"], M)
        np.testing.assert_equal(data["t"], 100)
        np.testing.assert_array_equal(pred["ids"], ids)
        np.testing.assert_array_equal(pred["y"], y)
        np.testing.assert_array_equal(pred["seeds"], data["seeds"])
        table = rows(folder / "metrics.csv")
        np.testing.assert_array_equal(pred["seeds"], [int(r["seed"]) for r in table])
        if len(set(data["seeds"])) != len(table):
            raise ValueError("Noise seeds must be distinct")
        diff = (pred["up"] == y).astype(np.int8) - (pred["pixels"] == y)
        for layer in ("up", "pixels"):
            np.testing.assert_equal(pred[layer].shape, (len(table), M))
            if not np.isin(pred[layer], np.arange(10)).all():
                raise ValueError(f"Unexpected test prediction in {layer}")
            np.testing.assert_array_equal((pred[layer] == y).mean(1), [float(r[layer + "_accuracy"]) for r in table])
            idx = data["seeds"].index(data["archive_seed"])
            np.testing.assert_equal((pred[layer][idx] == old[f"{layer}_100"]).mean(),
                                    data["archived_seed_prediction_agreement"][layer])
        np.testing.assert_allclose(diff.mean(1), [float(r["delta"]) for r in table])
        np.testing.assert_allclose(diff.mean(), data["mean_delta"])
        draws = np.random.default_rng(SEED).integers(0, M, size=(3000, M))
        np.testing.assert_allclose(np.quantile(diff.mean(0)[draws].mean(1), [.025, .975]), data["paired_ci"])


def verify_recall(y, ids, old):
    folder = ROOT / "跨时间步分析"
    classes = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
    table = rows(folder / "class_recall.csv")
    with np.load(folder / "cross_predictions.npz") as cross:
        np.testing.assert_array_equal(cross["ids"], ids)
        np.testing.assert_array_equal(cross["y"], y)
        pairs = {"pixels_to_up_mlp_t100": (old["pixels_100"], old["up_100"]),
                 "t100_to_t0_linear_mean_correction": (cross["up_100_0"], cross["up_0_centered"])}
        keys = [(r["comparison"], r["class_name"]) for r in table]
        if sorted(keys) != sorted((k, c) for k in pairs for c in classes):
            raise ValueError("Class recall table is incomplete")
        for r in table:
            i = classes.index(r["class_name"])
            a, b = (guess[y == i] == i for guess in pairs[r["comparison"]])
            np.testing.assert_array_equal([len(a), a.sum(), b.sum(), (~a & b).sum(), (a & ~b).sum()],
                                          [int(r[k]) for k in ("n", "correct_before", "correct_after", "gained", "lost")])
            np.testing.assert_allclose([a.mean(), b.mean(), 100*(b.mean() - a.mean())],
                                       [float(r[k]) for k in ("recall_before", "recall_after", "delta_pp")], atol=1e-10)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        x, y, ids = dataset()
        with np.load(OUT / "predictions.npz") as old:
            np.testing.assert_array_equal(old["ids"], ids[TEST:])
            np.testing.assert_array_equal(old["y"], y[TEST:])
            verify_baselines(x, y, ids, old)
            verify_noise(y[TEST:], ids[TEST:], old)
            verify_recall(y[TEST:], ids[TEST:], old)
    print("Verified two AE/VAE checkpoints and their probes, three test noise draws, and twenty class-specific recalls.")
