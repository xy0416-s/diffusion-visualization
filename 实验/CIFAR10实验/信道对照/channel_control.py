"""Compare clean-trained and channel-matched MLPs using the same received test vectors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import MAIN, M, N, OUT, SEED, TEST, mlp_probe, predict  # noqa: E402

SNRS, BITS, REPS = (0, 5, 10, 20), (4, 6, 8), 5
TRAIN_SEED, VAL_SEED, BOOT_SEED = 30142, 40142, 50142
BOOT_REPS = 2000


def receive(signal, eps, sigma, bits):
    step = 8 / (2**bits - 1)
    received = signal + sigma * eps
    return np.asarray(np.round((received.clip(-4, 4) + 4) / step) * step - 4,
                      dtype=np.float32, order="C")


def load_inputs():
    with np.load(OUT / "features64.npz") as f, np.load(OUT / "split.npz") as split:
        y, ids = f["y"], f["ids"]
        np.testing.assert_array_equal(split["y"], y)
        np.testing.assert_array_equal(split["ids"], ids)
        np.testing.assert_array_equal(split["sizes"], [N, TEST - N, M])
        if len(np.unique(ids)) != TEST + M:
            raise ValueError("Duplicate image IDs")
        features = {name: f[name] for name in MAIN}
    for key, z in features.items():
        if z.shape != (TEST + M, 64) or not np.isfinite(z).all():
            raise ValueError(f"Invalid input features for {key}")
    return features, y, ids


def fit(features, y):
    torch.set_num_threads(1)
    test_draws = [np.random.default_rng(SEED + 100 + rep).standard_normal((M, 64))
                  for rep in range(REPS)]
    train_draw = np.random.default_rng(TRAIN_SEED).standard_normal((N, 64))
    val_draw = np.random.default_rng(VAL_SEED).standard_normal((TEST - N, 64))
    train_val_y = y[:TEST].copy()
    # model x snr x bits x noise draw x image
    shape = (len(MAIN), len(SNRS), len(BITS))
    clean, matched = (np.empty(shape + (REPS, M), dtype=np.uint8) for _ in range(2))
    epochs = np.empty(shape + (2,), dtype=np.int16)
    for i, name in enumerate(MAIN):
        z = features[name]
        clean_net, clean_epoch = mlp_probe(z[:TEST], train_val_y)
        power = np.mean(z[:N]**2)
        for j, snr in enumerate(SNRS):
            sigma = float(np.sqrt(power * 10**(-snr / 10)))
            for k, bits in enumerate(BITS):
                train = receive(z[:N], train_draw, sigma, bits)
                val = receive(z[N:TEST], val_draw, sigma, bits)
                matched_net, matched_epoch = mlp_probe(np.concatenate([train, val]), train_val_y)
                epochs[i, j, k] = (clean_epoch, matched_epoch)
                for r, eps in enumerate(test_draws):
                    test = receive(z[TEST:], eps, sigma, bits)
                    clean[i, j, k, r] = predict(clean_net, test)
                    matched[i, j, k, r] = predict(matched_net, test)
        print(f"Fitted {name}", flush=True)
    return clean, matched, epochs


def csv_bytes(rows):
    import io
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def summarize(clean, matched, epochs, labels):
    shape = (len(MAIN), len(SNRS), len(BITS))
    if (clean.shape != matched.shape or clean.shape != shape + (REPS, M) or
            epochs.shape != shape + (2,) or (clean > 9).any() or (matched > 9).any() or
            ((epochs < 1) | (epochs > 30)).any()):
        raise ValueError("Invalid prediction or epoch array")
    with (OUT / "channel.csv").open() as f:
        historical = {(r["name"], int(r["snr_db"]), int(r["bits"]), int(r["repeat"])):
                      float(r["accuracy"]) for r in csv.DictReader(f)}
    if len(historical) != len(MAIN)*len(SNRS)*len(BITS)*REPS:
        raise ValueError("Unexpected archived condition count")
    # Repeat predictions for an image are paired and never resampled as independent trials.
    draws = np.random.default_rng(BOOT_SEED).integers(M, size=(BOOT_REPS, M), dtype=np.int32)
    details, stats = [], []
    for i, name in enumerate(MAIN):
        for j, snr in enumerate(SNRS):
            for k, bits in enumerate(BITS):
                c, m = clean[i, j, k] == labels, matched[i, j, k] == labels
                base = dict(name=name, snr_db=snr, bits=bits)
                for r, (ca, ma) in enumerate(zip(c.mean(1), m.mean(1), strict=True)):
                    if historical[name, snr, bits, r] != ca:
                        raise ValueError(f"Clean result disagrees with archived row {base}, repeat={r}")
                    details.append(dict(**base, repeat=r, clean_acc=ca, matched_acc=ma))
                d = m.mean(0) - c.mean(0)
                lo, hi = np.quantile(d[draws].mean(1), [0.025, 0.975])
                stats.append(dict(**base, clean_acc=c.mean(), matched_acc=m.mean(),
                                  delta=d.mean(), ci_lo=lo, ci_hi=hi,
                                  clean_epoch=epochs[i, j, k, 0],
                                  matched_epoch=epochs[i, j, k, 1]))
    return {"summary.csv": csv_bytes(stats), "repeats.csv": csv_bytes(details)}


def provenance():
    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    sources = [OUT / "split.npz", OUT / "features64.npz", OUT / "channel.csv",
               HERE.parent / "evaluate.py", HERE.parent / "features.py", Path(__file__).resolve()]
    return dict(sources={str(p.relative_to(HERE.parent)): sha(p) for p in sources},
                models=MAIN, snrs_db=SNRS, bits=BITS, test_noise_seeds=list(range(SEED+100, SEED+100+REPS)),
                train_noise_seed=TRAIN_SEED, val_noise_seed=VAL_SEED, bootstrap_seed=BOOT_SEED,
                bootstrap_reps=BOOT_REPS, fit_seed=SEED, numpy=np.__version__, torch=torch.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute tables from saved predictions")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    features, labels, ids = load_inputs()
    out = args.out
    archive = out / "predictions.npz"
    if args.verify:
        with np.load(archive) as saved:
            np.testing.assert_array_equal(saved["ids"], ids[TEST:])
            np.testing.assert_array_equal(saved["labels"], labels[TEST:])
            clean, matched, epochs = saved["clean"], saved["matched"], saved["epochs"]
    else:
        clean, matched, epochs = fit(features, labels)
    files = summarize(clean, matched, epochs, labels[TEST:])
    files["manifest.json"] = (json.dumps(provenance(), indent=2, ensure_ascii=False) + "\n").encode()
    if args.verify:
        for name, value in files.items():
            if (out / name).read_bytes() != value:
                raise ValueError(f"Mismatch in {name}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive, clean=clean, matched=matched, epochs=epochs,
                            ids=ids[TEST:], labels=labels[TEST:])
        for name, value in files.items():
            (out / name).write_bytes(value)
    print("Verified 180 archived clean scores and 36 paired conditions.")


if __name__ == "__main__":
    main()
