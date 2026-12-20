"""Paired CIFAR-10 readouts on identical channel outputs; training never sees test rows."""
import argparse
import copy
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "信道对照"))
from channel_control import TRAIN_SEED, VAL_SEED, load_inputs, receive
from evaluate import M, N, SEED, TEST, mlp_probe

SNRS, EXTRA, DRAWS = (0, 5, 10, 20), (73, 91), 5
METHODS = ("direct", "same_capacity_ce", "feature_restore")
TRAINING = ("clean", "matched")


class ResidualReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.resid = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
        nn.init.zeros_(self.resid[-1].weight)
        nn.init.zeros_(self.resid[-1].bias)
        self.head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, observed):
        estimated = observed + self.resid(observed)
        return self.head(estimated), estimated


def train_model(kind, observations, reference, y, seed):
    if len(y) != TEST or observations.shape != reference.shape or observations.shape != (TEST, 64):
        raise ValueError("Expected training and validation input only")
    if kind == 0:
        if seed != SEED:
            raise ValueError("Historical MLP uses seed 42")
        return mlp_probe(observations, y)
    torch.manual_seed(seed)
    net = ResidualReadout()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    x, z, labels = (torch.from_numpy(a) for a in (observations, reference, y))
    best = float("inf")
    for epoch in range(1, 31):
        for idx in torch.randperm(N).split(128):
            logits, estimate = net(x[idx])
            loss = nn.functional.cross_entropy(logits, labels[idx])
            if kind == 2:
                loss = loss + nn.functional.mse_loss(estimate, z[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ce = nn.functional.cross_entropy(net(x[N:])[0], labels[N:]).item()
        if ce < best:
            best, state, chosen = ce, copy.deepcopy(net.state_dict()), epoch
    net.load_state_dict(state)
    return net.eval(), chosen


@torch.no_grad()
def measure(net, x, reference):
    observed = torch.from_numpy(x)
    result = net(observed)
    if isinstance(result, tuple):
        logits, estimate = result
    else:
        logits, estimate = result, observed
    mse = (estimate - torch.from_numpy(reference)).square().mean(1)
    return logits.argmax(1).numpy(), mse.numpy()


def run(z, y):
    torch.set_num_threads(1)
    eps = [np.random.default_rng(SEED + 100 + r).standard_normal((M, 64)) for r in range(DRAWS)]
    train_eps = np.random.default_rng(TRAIN_SEED).standard_normal((N, 64))
    valid_eps = np.random.default_rng(VAL_SEED).standard_normal((TEST - N, 64))
    dims = (3, 2, len(SNRS), DRAWS, M)
    preds, mse = np.empty(dims, dtype=np.uint8), np.empty(dims, dtype=np.float32)
    epochs = np.empty(dims[:3], dtype=np.uint8)
    extra_pred = np.empty((len(EXTRA), 2, DRAWS, M), dtype=np.uint8)
    extra_epochs = np.empty((len(EXTRA), 2), dtype=np.uint8)
    options = {}
    for j, snr in enumerate(SNRS):
        sigma = float(np.sqrt(np.mean(z[:N]**2) * 10**(-snr / 10)))
        test = [receive(z[TEST:], e, sigma, 8) for e in eps]
        matched = np.concatenate([receive(z[:N], train_eps, sigma, 8),
                                  receive(z[N:TEST], valid_eps, sigma, 8)])
        for t, training in enumerate((z[:TEST], matched)):
            for k in range(3):
                key = (k, j if t else -1)
                if key not in options:
                    options[key] = train_model(k, training, z[:TEST], y[:TEST], SEED)
                net, epochs[k, t, j] = options[key]
                for r, x in enumerate(test):
                    preds[k, t, j, r], mse[k, t, j, r] = measure(net, x, z[TEST:])
        if j == 0:
            for i, seed in enumerate(EXTRA):
                for k in (1, 2):
                    net, extra_epochs[i, k-1] = train_model(k, matched, z[:TEST], y[:TEST], seed)
                    for r, x in enumerate(test):
                        extra_pred[i, k-1, r], _ = measure(net, x, z[TEST:])
        print(f"Finished {snr} dB", flush=True)
    return dict(pred=preds, mse=mse, epochs=epochs, extra_pred=extra_pred, extra_epochs=extra_epochs)


def interval(before, after, idx):
    diffs = after.astype(np.int8) - before.astype(np.int8)
    by_image = diffs.mean(0)
    low, high = np.quantile(by_image[idx].mean(1), [.025, .975])
    return dict(gained=int((diffs == 1).sum()), lost=int((diffs == -1).sum()),
                net=int(diffs.sum()), delta=float(by_image.mean()), ci_lo=low, ci_hi=high)


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(saved, labels):
    pred, mse, epochs = saved["pred"], saved["mse"], saved["epochs"]
    np.testing.assert_equal(pred.shape, (3, 2, 4, DRAWS, M))
    np.testing.assert_equal(mse.shape, pred.shape)
    np.testing.assert_equal(epochs.shape, (3, 2, 4))
    np.testing.assert_equal(saved["extra_pred"].shape, (2, 2, DRAWS, M))
    np.testing.assert_equal(saved["extra_epochs"].shape, (2, 2))
    if (any(not np.isin(a, np.arange(10)).all() for a in (pred, saved["extra_pred"]))
        or any(not np.isin(a, np.arange(1, 31)).all() for a in (epochs, saved["extra_epochs"]))
        or not np.isfinite(mse).all() or (mse < 0).any()):
        raise ValueError("Invalid predictions, errors or epochs")
    # Independent per-image predictions archived in the previous clean/matched channel experiment.
    with np.load(BASE / "信道对照/predictions.npz") as old:
        np.testing.assert_array_equal(saved["ids"], old["ids"])
        np.testing.assert_array_equal(labels, old["labels"])
        for t, kind in enumerate(TRAINING):
            np.testing.assert_array_equal(pred[0, t], old[kind][2, :, 2])
    idx = np.random.default_rng(66542).integers(M, size=(2000, M), dtype=np.int32)
    acc = pred == labels
    results, contrasts = [], []
    for t, training in enumerate(TRAINING):
        for j, snr in enumerate(SNRS):
            group = dict(seed=SEED, training=training, snr_db=snr)
            for k, name in enumerate(METHODS):
                results.append(dict(**group, receiver=name, epoch=epochs[k, t, j],
                                    accuracy=float(acc[k, t, j].mean()),
                                    feature_mse=float(mse[k, t, j].mean(dtype=np.float64))))
            for k in (0, 1):
                contrasts.append(dict(**group, first=METHODS[2], second=METHODS[k],
                                        **interval(acc[k, t, j], acc[2, t, j], idx)))
    for i, seed in enumerate(EXTRA):
        a, b = saved["extra_pred"][i] == labels
        contrasts.append(dict(seed=seed, training="matched", snr_db=0, first=METHODS[2],
                              second=METHODS[1], **interval(a, b, idx)))
    sources = [HERE / "固定方案.md", HERE / "receiver.py", BASE / "evaluate.py",
               BASE / "信道对照/channel_control.py", BASE / "信道对照/predictions.npz",
               BASE / "results/features64.npz", BASE / "results/split.npz"]
    torch.manual_seed(SEED)
    residual = ResidualReadout()
    metadata = dict(input_sha256={str(p.relative_to(BASE)): digest(p) for p in sources},
                    methods=METHODS, training=TRAINING, snr_db=SNRS, bits=8, dims=64,
                    test_draws=[SEED + 100 + i for i in range(DRAWS)], train_noise_seed=TRAIN_SEED,
                    validation_noise_seed=VAL_SEED, main_fit_seed=SEED, extra_fit_seeds_at_matched_0=EXTRA,
                    bootstrap_seed=66542, bootstrap_repeats=2000, torch=str(torch.__version__), numpy=np.__version__,
                    parameter_counts=[sum(p.numel() for p in residual.head.parameters()),
                                      *[sum(p.numel() for p in residual.parameters())]*2])
    return {"receivers.csv": csv_bytes(results), "contrasts.csv": csv_bytes(contrasts),
            "manifest.json": (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    features, y, ids = load_inputs()
    path = args.out / "paired_outputs.npz"
    if args.verify:
        with np.load(path) as archive:
            saved = dict(archive)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        saved = run(features["mid_100"], y)
        saved.update(ids=ids[TEST:], labels=y[TEST:])
    np.testing.assert_array_equal(saved["ids"], ids[TEST:])
    np.testing.assert_array_equal(saved["labels"], y[TEST:])
    outputs = summarize(saved, y[TEST:])
    if args.verify:
        for name, data in outputs.items():
            if (args.out / name).read_bytes() != data:
                raise ValueError(f"Could not reproduce {name}")
    else:
        np.savez_compressed(path, **saved)
        for name, data in outputs.items():
            (args.out / name).write_bytes(data)
    print("Verified 24 receiver results, 18 paired contrasts, and both archived direct readouts.")


if __name__ == "__main__":
    main()
