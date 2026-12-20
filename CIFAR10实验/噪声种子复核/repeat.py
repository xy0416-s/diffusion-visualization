"""Hold t=100 PCA/scaler/probes fixed and vary the test diffusion noise only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import mlp_probe, predict
from features import DATA, DEVICE, OUT, SEED, SIZES, check, dataset

N, V, M = SIZES
TEST = N + V
T = 100
BASE = SEED + 1
SEEDS = (BASE, BASE + 1, BASE + 2)
WEIGHTS = "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"


def readout(x, y, expected):
    pca = PCA(64, svd_solver="randomized", random_state=SEED).fit(x[:N])
    reduced = pca.transform(x)
    scale = StandardScaler().fit(reduced[:N])
    z = np.ascontiguousarray(scale.transform(reduced), dtype=np.float32)
    net, _ = mlp_probe(z[:TEST], y[:TEST])
    reference = predict(net, z[TEST:])
    np.testing.assert_array_equal(reference, expected)
    def classify(raw):
        return predict(net, scale.transform(pca.transform(raw)))
    return classify


@torch.inference_mode()
def new_inputs(unet, scheduler, images, seed, dtype):
    noisy = scheduler.add_noise(images, torch.randn(images.shape, generator=torch.Generator().manual_seed(seed)),
                                torch.tensor([T]))[TEST:]
    activations = []
    def capture(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        activations.append(torch.nn.functional.adaptive_avg_pool2d(h.float(), (2, 2)).flatten(1).cpu())
    hook = unet.up_blocks[1].register_forward_hook(capture)
    try:
        for batch in noisy.split(32):
            unet(batch.to(DEVICE, dtype=dtype), T)
    finally:
        hook.remove()
    return {"pixels": noisy.flatten(1).numpy(), "up": torch.cat(activations).numpy()}


def run(output):
    torch.set_num_threads(1)
    images, y, ids = dataset()
    probes, preds, archived = {}, {}, {}
    with (np.load(OUT / "ddpm_100.npz") as raw, np.load(OUT / "predictions.npz") as old,
          np.load(OUT / "split.npz") as split):
        np.testing.assert_array_equal(ids, raw["ids"])
        np.testing.assert_array_equal(ids[TEST:], old["ids"])
        np.testing.assert_array_equal(y[TEST:], old["y"])
        np.testing.assert_array_equal(ids, split["ids"])
        np.testing.assert_array_equal(y, split["y"])
        for layer in ("up", "pixels"):
            archived[layer] = old[f"{layer}_{T}"]
            probes[layer] = readout(raw[layer], y, archived[layer])
            preds[layer] = []
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), local_files_only=True, use_safetensors=True,
                                               output_loading_info=True, low_cpu_mem_usage=False)
    if any(info.values()):
        raise ValueError(info)
    dtype = torch.float16 if DEVICE == "mps" else torch.float32
    model.eval().to(DEVICE, dtype=dtype)
    sched = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    for seed in SEEDS:
        inputs = new_inputs(model, sched, images, seed, dtype)
        for layer, features in inputs.items():
            if not np.isfinite(features).all():
                raise ValueError(f"Nonfinite {layer} activation at seed {seed}")
            preds[layer].append(probes[layer](features))
    truth = y[TEST:]
    arrays = {k: np.stack(v) for k, v in preds.items()}
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "predictions.npz", ids=ids[TEST:], y=truth, seeds=SEEDS, **arrays)
    u, p = arrays["up"] == truth, arrays["pixels"] == truth
    diff = u.astype(np.int8) - p
    rows = [dict(seed=s, up_accuracy=float(a), pixels_accuracy=float(b), delta=float(d))
            for s, a, b, d in zip(SEEDS, u.mean(1), p.mean(1), diff.mean(1))]
    with (output / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    idx = np.random.default_rng(SEED).integers(0, M, size=(3000, M))
    ci = np.quantile(diff.mean(0)[idx].mean(1), [.025, .975])
    metadata = dict(t=T, seeds=SEEDS, device_all_test_runs=DEVICE, dtype_all_test_runs=str(dtype),
                    archived_seed_prediction_agreement={k: float((arr[0] == archived[k]).mean()) for k, arr in arrays.items()},
                    archive_seed=BASE, weights_sha256=WEIGHTS, torch=str(torch.__version__),
                    numpy=np.__version__, n_test=M, mean_delta=float(diff.mean()), paired_ci=ci.tolist())
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(rows, metadata, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE, help="Directory for the new noise repeats")
    with threadpool_limits(limits=2, user_api="blas"):
        run(cli.parse_args().out)
