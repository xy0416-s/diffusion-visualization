"""Fit 64-D representations and probes without using test labels for selection."""
import copy
import csv
import argparse

import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import LAYERS, OUT, SEED, SIZES, TIMES

N, V, M = SIZES
TEST = N + V
MAIN = ("AE", "VAE", "mid_100")


def save_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mlp_probe(x, y):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    best = float("inf")
    for epoch in range(1, 31):
        for idx in torch.randperm(N).split(128):
            loss = criterion(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = criterion(net(x[N:TEST]), y[N:TEST]).item()
        if val < best:
            best, state, best_epoch = val, copy.deepcopy(net.state_dict()), epoch
    net.load_state_dict(state)
    return net.eval(), best_epoch


@torch.no_grad()
def predict(net, z):
    return net(torch.as_tensor(z, dtype=torch.float32)).argmax(1).numpy()


def channel(name, net, z, y):
    # Same standardized noise draws for each representation, paired across bit rates.
    rows = []
    for snr in (0, 5, 10, 20):
        sigma = float(np.sqrt(np.mean(z[:N]**2) * 10**(-snr / 10)))
        for rep in range(5):
            eps = np.random.default_rng(SEED + 100 + rep).standard_normal((M, 64))
            received = z[TEST:] + sigma * eps
            for bits in (4, 6, 8):
                step = 8 / (2**bits - 1)
                quantized = np.round((received.clip(-4, 4) + 4) / step) * step - 4
                acc = accuracy_score(y[TEST:], predict(net, quantized))
                rows.append(dict(name=name, snr_db=snr, bits=bits, repeat=rep, accuracy=acc))
    return rows


def evaluate():
    split = np.load(OUT / "split.npz")
    y, ids = split["y"], split["ids"]
    assert tuple(split["sizes"]) == SIZES
    scores, experiments, features, predictions = [], [], {}, {}
    torch.set_num_threads(1)
    for key in (*TIMES, "AE", "VAE"):
        baseline = isinstance(key, str)
        path = OUT / (f"{key}.npz" if baseline else f"ddpm_{key}.npz")
        with np.load(path) as raw:
            np.testing.assert_array_equal(ids, raw["ids"])
            for layer in (["z"] if baseline else LAYERS):
                name = key if baseline else f"{layer}_{key}"
                x = raw[layer]
                if baseline:
                    projected, retained = x, 1.
                else:
                    pca = PCA(64, svd_solver="randomized", random_state=SEED).fit(x[:N])
                    projected = pca.transform(x)
                    retained = float(pca.explained_variance_ratio_.sum())
                z = StandardScaler().fit(projected[:N]).transform(projected)
                z = np.ascontiguousarray(z, dtype=np.float32)
                assert z.shape == (len(ids), 64) and np.isfinite(z).all()
                features[name] = z
                linear = LogisticRegression(C=0.1, max_iter=500).fit(z[:N], y[:N])
                linear_pred = linear.predict(z[TEST:])
                net, epoch = mlp_probe(z, y)
                pred = predict(net, z[TEST:])
                predictions[name] = pred
                predictions[name + "_linear"] = linear_pred
                row = dict(name=name, retained_variance=retained, best_epoch=epoch,
                           linear_acc=accuracy_score(y[TEST:], linear_pred),
                           linear_f1=f1_score(y[TEST:], linear_pred, average="macro"),
                           mlp_acc=accuracy_score(y[TEST:], pred),
                           mlp_f1=f1_score(y[TEST:], pred, average="macro"))
                scores.append(row)
                print(name, round(row["linear_acc"], 4), round(row["mlp_acc"], 4), flush=True)
                if name in MAIN:
                    experiments.extend(channel(name, net, z, y))
    np.savez(OUT / "features64.npz", **features, ids=ids, y=y)
    np.savez(OUT / "predictions.npz", **predictions, y=y[TEST:], ids=ids[TEST:])
    save_table("metrics.csv", scores)
    save_table("channel.csv", experiments)


def project():
    import umap
    from sklearn.manifold import TSNE
    data = np.load(OUT / "features64.npz")
    projections = dict(ids=data["ids"][TEST:], y=data["y"][TEST:])
    for name in (*MAIN, "mid_0", "mid_300", "mid_600", "mid_900"):
        z = data[name][TEST:]
        for d in ([2, 3] if name in MAIN else [2]):
            models = {"umap": umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", compatibility_layout=True,
                                       n_components=d, random_state=SEED, n_jobs=1)}
            if name in MAIN:
                models["tsne"] = TSNE(n_components=d, perplexity=30, random_state=SEED,
                                      init="pca", max_iter=1000, learning_rate="auto", n_jobs=1)
            for method, model in models.items():
                key = f"{method}_{d}_{name}"
                embedding = model.fit_transform(z)
                assert embedding.shape == (M, d) and np.isfinite(embedding).all()
                projections[key] = embedding
                print(key, flush=True)
    np.savez(OUT / "projections.npz", **projections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if not args.project_only:
            evaluate()
        project()
