"""Validation-selected AE/VAE extensions using the original CIFAR split and probes."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from baselines import Autoencoder
from evaluate import mlp_probe, predict
from features import OUT, SEED, SIZES, dataset

MAX_EPOCHS, PATIENCE, MIN_DELTA = 125, 12, 0.0005
N, V, _ = SIZES
TEST = N + V


def fit_one(name, x, y, ids):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    net = Autoencoder(variational=name == "VAE")
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    best = anchor = float("inf")
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        for idx in torch.randperm(N).split(128):
            batch = x[idx]
            recon, _, kl = net(batch)
            loss = (recon - batch).square().mean() + 0.0002 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_mse = (net(x[N:TEST])[0] - x[N:TEST]).square().mean().item()
        if not np.isfinite(val_mse):
            raise ValueError(f"{name} validation diverged at epoch {epoch}")
        history.append(val_mse)
        if val_mse < best:
            best, best_epoch, state = val_mse, epoch, copy.deepcopy(net.state_dict())
        if val_mse < anchor - MIN_DELTA:
            anchor, anchor_epoch = val_mse, epoch
        if epoch % 10 == 0:
            print(name, epoch, val_mse, flush=True)
        if epoch - anchor_epoch >= PATIENCE:
            break
    net.load_state_dict(state)
    with torch.inference_mode():
        latents = torch.cat([net(b)[1] for b in x.split(256)]).numpy()
        mse = (net(x[TEST:])[0] - x[TEST:]).square().mean().item()
    z = np.ascontiguousarray(StandardScaler().fit(latents[:N]).transform(latents), dtype=np.float32)
    torch.set_num_threads(1)
    lp = LogisticRegression(C=0.1, max_iter=500).fit(z[:N], y[:N])
    probe, probe_epoch = mlp_probe(z[:TEST], y[:TEST])
    linear, mlp = lp.predict(z[TEST:]), predict(probe, z[TEST:])
    old_history = json.loads((OUT / f"{name}.json").read_text())["val_mse"]
    with np.load(OUT / "predictions.npz") as old:
        np.testing.assert_array_equal(old["ids"], ids[TEST:])
        np.testing.assert_array_equal(old["y"], y[TEST:])
        old_prediction = old[name]
    rng = np.random.default_rng(SEED)
    delta = (mlp == y[TEST:]).astype(np.int8) - (old_prediction == y[TEST:])
    ci = np.quantile(delta[rng.integers(0, len(delta), size=(3000, len(delta)))].mean(1), [.025, .975])
    stats = dict(model=name, seed=SEED, patience=PATIENCE, min_delta=MIN_DELTA, cap=MAX_EPOCHS,
                 epochs=len(history), best_epoch=best_epoch, early_stopped=(epoch-anchor_epoch >= PATIENCE),
                 best_val_mse=best, test_mse=mse, history=history,
                 max_abs_diff_first_25=float(np.max(np.abs(np.array(history[:25]) - old_history))),
                 linear_accuracy=float(np.mean(linear == y[TEST:])), mlp_accuracy=float(np.mean(mlp == y[TEST:])),
                 probe_epoch=probe_epoch, mlp_delta=float(delta.mean()), mlp_delta_ci=ci.tolist())
    torch.save(state, HERE / f"{name}.pt")
    np.savez_compressed(HERE / f"{name}.npz", z=latents, ids=ids, y=y, linear=linear, mlp=mlp)
    (HERE / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(name, "finished", {k:v for k,v in stats.items() if k != "history"}, flush=True)


def main():
    x, y, ids = dataset()
    with np.load(OUT / "split.npz") as split:
        np.testing.assert_array_equal(ids, split["ids"])
        np.testing.assert_array_equal(y, split["y"])
        np.testing.assert_array_equal(SIZES, split["sizes"])
    with threadpool_limits(limits=2, user_api="blas"):
        for name in ("AE", "VAE"):
            fit_one(name, x, y, ids)


if __name__ == "__main__":
    main()
