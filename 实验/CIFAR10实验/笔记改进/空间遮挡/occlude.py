"""Measure whether class-score contributions predict effects of equal-area input occlusion."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import chance
import torch
from diffusers import DDPMScheduler, UNet2DModel
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from features import DATA, DEVICE, OUT, SEED, SIZES, check, dataset

T = 100
N, V, M = SIZES
START = N + V
PER_CLASS = 40
WEIGHTS = "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"


def get_probe(ids, y):
    with np.load(OUT / "ddpm_100.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], ids)
        raw = cache["up"]
    pca = PCA(64, svd_solver="randomized", random_state=SEED).fit(raw[:N])
    projected = pca.transform(raw)
    scale = StandardScaler().fit(projected[:N])
    z = scale.transform(projected)
    probe = LogisticRegression(C=.1, max_iter=500).fit(z[:N], y[:N])
    with np.load(OUT / "predictions.npz") as old:
        np.testing.assert_array_equal(ids[START:], old["ids"])
        np.testing.assert_array_equal(y[START:], old["y"])
        np.testing.assert_array_equal(probe.predict(z[START:]), old["up_100_linear"])
    weight = (probe.coef_ / scale.scale_) @ pca.components_
    mean = raw[:N].mean(0, dtype=np.float64)
    def score(rows):
        return probe.decision_function(scale.transform(pca.transform(rows)))
    return weight, mean, score, score(raw[START:])


def tile_contributions(activ, coeff, mean):
    """Sum gradient times centered activation over four-by-four input-aligned tiles."""
    n, c, h, w = activ.shape
    if h % 4 or w % 4:
        raise ValueError(f"Cannot align a 4x4 grid to layer shape {activ.shape}")
    # Subaxes are quadrant row, within-quadrant row, quadrant column, within-quadrant column.
    a = activ.reshape(n, c, 2, h//2, 2, w//2)
    centered = a - mean.reshape(1, c, 2, 1, 2, 1)
    contributions = (centered * coeff.reshape(n, c, 2, 1, 2, 1)).sum(1) / ((h//2)*(w//2))
    return contributions.reshape(n, 4, h//4, 4, w//4).sum((2, 4)).reshape(n, 16)


def summaries(truth, original, masked, response, rivals):
    n = len(truth)
    row = np.arange(n)
    margin = original[row, truth] - original[row, rivals]
    score_drop = margin[:, None] - (masked[row, :, truth] - masked[row, :, rivals])
    correct = masked.argmax(2) == truth[:, None]
    highest, lowest = response.argmax(1), response.argmin(1)
    rand = np.random.default_rng(SEED)
    draws = np.concatenate([rand.choice(np.flatnonzero(truth == c), (3000, PER_CLASS)) for c in range(10)], axis=1)
    results = []
    for label, after, acc in (("highest", score_drop[row, highest], correct[row, highest]),
                              ("uniform", score_drop.mean(1), correct.mean(1)),
                              ("lowest", score_drop[row, lowest], correct[row, lowest])):
        delta = after - score_drop.mean(1)
        ci = np.quantile(delta[draws].mean(1), [.025, .975])
        results.append(dict(region=label, n_images=n, mean_margin_drop=float(after.mean()),
                            delta_vs_uniform=float(delta.mean()), low95=float(ci[0]), high95=float(ci[1]),
                            post_mask_accuracy=float(acc.mean())))
    return results


def table_bytes(rows):
    import io
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    x, y, ids = dataset()
    index = START + np.sort(np.concatenate([np.flatnonzero(y[START:] == c)[:PER_CLASS] for c in range(10)]))
    y_sel = y[index]
    weight, mean, score, cached = get_probe(ids, y)
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, loading = UNet2DModel.from_pretrained(str(DATA), use_safetensors=True, local_files_only=True,
                                                 output_loading_info=True, low_cpu_mem_usage=False)
    if any(loading.values()):
        raise ValueError(loading)
    dtype = torch.float16 if DEVICE == "mps" else torch.float32
    model.eval().to(DEVICE, dtype=dtype)
    sched = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    alpha = sched.alphas_cumprod[T]
    color = x[:N].mean((0, 2, 3)).reshape(1, 3, 1, 1)
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(SEED+1))[index]
    images = x[index]
    original, altered, tiles, rivals = [], [], [], []
    baseline = score(mean[None].astype(np.float32))[0]
    captured = []
    def capture(_module, _args, output):
        captured.append(output[0] if isinstance(output, tuple) else output)
    hook = model.up_blocks[1].register_forward_hook(capture)
    def features(batch):
        model(batch.to(DEVICE, dtype=dtype), T)
        (act,) = captured
        captured.clear()
        return act.float()
    def pooled(a):
        return torch.nn.functional.adaptive_avg_pool2d(a, (2, 2)).flatten(1).cpu().numpy()
    max_error = 0.
    try:
        for i in range(0, len(images), 32):
            clean = images[i:i+32]
            noise_term = (1-alpha).sqrt() * eps[i:i+32]
            a = features(alpha.sqrt()*clean + noise_term)
            s = score(pooled(a))
            label = y_sel[i:i+len(clean)]
            competitors = s.copy()
            row = np.arange(len(label))
            competitors[row, label] = -np.inf
            alt = competitors.argmax(1)
            response = tile_contributions(a.cpu().numpy(), weight[label]-weight[alt], mean)
            target = s[row, label] - s[row, alt] - (baseline[label]-baseline[alt])
            max_error = max(max_error, float(np.max(np.abs(response.sum(1) - target))))
            if not np.allclose(response.sum(1), target, atol=1e-3, rtol=2e-4):
                raise ValueError("Linear score decomposition failed")
            block_scores = []
            for k in range(16):
                r, c = divmod(k, 4)
                masked = clean.clone()
                masked[:, :, 8*r:8*r+8, 8*c:8*c+8] = color
                block_scores.append(score(pooled(features(alpha.sqrt()*masked + noise_term))))
            original.append(s)
            altered.append(np.stack(block_scores, axis=1))
            tiles.append(response)
            rivals.append(alt)
    finally:
        hook.remove()
    base, masked, response, alt = map(np.concatenate, (original, altered, tiles, rivals))
    agreement = float((cached[index - START].argmax(1) == base.argmax(1)).mean())
    if DEVICE == "mps" and agreement != 1:
        raise ValueError(f"Unmasked predictions differ from original MPS archive: {agreement}")
    rows = summaries(y_sel, base, masked, response, alt)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"scores.npz", ids=ids[index], y=y_sel, original=base, masked=masked,
                        tile_contributions=response, rivals=alt,
                        centered_margin=base[np.arange(len(alt)), y_sel]-base[np.arange(len(alt)), alt]
                                        -(baseline[y_sel]-baseline[alt]))
    (out/"metrics.csv").write_bytes(table_bytes(rows))
    chance.run(out, verify=False)
    meta = dict(t=T, n=len(index), seed_noise=SEED+1, weights_sha256=WEIGHTS,
                device=DEVICE, dtype=str(dtype), raw_activation_shape=list(a.shape[1:]),
                max_decomposition_error=max_error, cached_prediction_agreement=agreement,
                baseline_accuracy=float((base.argmax(1) == y_sel).mean()), train_mean_rgb=color.flatten().tolist())
    (out/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(rows, meta, flush=True)


def verify(out):
    with np.load(out/"scores.npz") as f, np.load(OUT/"split.npz") as split:
        y = split["y"][START:]
        sel = np.sort(np.concatenate([np.flatnonzero(y == c)[:PER_CLASS] for c in range(10)]))
        np.testing.assert_array_equal(split["ids"][START:][sel], f["ids"])
        np.testing.assert_array_equal(y[sel], f["y"])
        assert f["masked"].shape == (400, 16, 10)
        assert np.isfinite(f["masked"]).all() and np.isfinite(f["original"]).all()
        comp = f["original"].copy()
        comp[np.arange(len(comp)), f["y"]] = -np.inf
        np.testing.assert_array_equal(f["rivals"], comp.argmax(1))
        np.testing.assert_allclose(f["tile_contributions"].sum(1), f["centered_margin"], atol=1e-3, rtol=2e-4)
        result = summaries(f["y"], f["original"], f["masked"], f["tile_contributions"], f["rivals"])
        if table_bytes(result) != (out/"metrics.csv").read_bytes():
            raise ValueError("Table differs from saved observations")
    print("Verified 400 selected IDs, score decompositions, 6400 perturbations and paired intervals.")
    chance.run(out, verify=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (verify if args.verify else run)(args.out)
