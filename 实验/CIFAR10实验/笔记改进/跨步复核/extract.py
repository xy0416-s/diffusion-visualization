"""Reproduce the frozen target-time activations for original and unused CIFAR images."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from features import DATA, OUT, check

SEEDS = (43, 144, 145)
SELECTION = 20261208
WEIGHTS = "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"


def images_and_ids():
    source = DATA / "cifar-10-binary.tar.gz"
    check(source, "md5", "c32a1d4ab5d03f1284b67883e8d87530")
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    with tarfile.open(source) as tar:
        batches = {}
        for item in tar:
            name = Path(item.name).stem
            if item.isfile() and name in names:
                batches[name] = np.frombuffer(tar.extractfile(item).read(), np.uint8).reshape(-1, 3073)
    data = np.vstack([batches[k] for k in names])
    with np.load(OUT / "split.npz") as split:
        original = split["ids"]
        np.testing.assert_array_equal(split["y"], data[original, 0])
        np.testing.assert_array_equal(split["sizes"], [4000, 1000, 2000])
    used_hash = {hashlib.sha256(row[1:]).digest() for row in data[:50000]}
    used_hash.update(hashlib.sha256(row[1:]).digest() for row in data[original[5000:]])
    excluded = set(original)
    rng = np.random.default_rng(SELECTION)
    fresh, counts = [], np.zeros(10, dtype=int)
    for i in rng.permutation(np.arange(50000, 60000)):
        cls = data[i, 0]
        if counts[cls] == 200 or i in excluded:
            continue
        digest = hashlib.sha256(data[i, 1:]).digest()
        if digest in used_hash:
            continue
        used_hash.add(digest)
        counts[cls] += 1
        fresh.append(i)
        if len(fresh) == 2000:
            break
    np.testing.assert_array_equal(counts, [200] * 10)
    ids = np.r_[original, fresh]
    np.testing.assert_equal(len(np.unique(ids)), 9000)
    imgs = np.ascontiguousarray(data[ids, 1:]).reshape(-1, 3, 32, 32)
    return imgs, data[ids, 0].astype(np.int64), ids


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True, exist_ok=True)
    raw, y, ids = images_and_ids()
    x = torch.from_numpy(raw).float() / 127.5 - 1
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    torch.set_num_threads(3)
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    net, load = UNet2DModel.from_pretrained(str(DATA), local_files_only=True,
        use_safetensors=True, output_loading_info=True, low_cpu_mem_usage=False)
    if any(load.values()):
        raise RuntimeError(load)
    net.eval().to(device, dtype=dtype)
    scheduler = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    activations = []

    def hook(module, args, result):
        h = result[0] if isinstance(result, tuple) else result
        activations.append(torch.nn.functional.adaptive_avg_pool2d(h.float(), (2, 2)).flatten(1).cpu())
    handle = net.up_blocks[1].register_forward_hook(hook)
    try:
        for seed in SEEDS:
            activations.clear()
            noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
            noisy = scheduler.add_noise(x, noise, torch.tensor([0]))
            for start in range(0, len(x), 32):
                net(noisy[start:start+32].to(device, dtype=dtype), 0)
            features = torch.cat(activations).numpy()
            if features.shape != (9000, 1024) or not np.isfinite(features).all():
                raise ValueError("Invalid target-time features")
            stage = out / f"staged_{seed}.npz"
            np.savez_compressed(stage, up=features, ids=ids, y=y)
            stage.replace(out / f"up_0_{seed}.npz")
            print(seed, features.shape, device, flush=True)
    finally:
        handle.remove()
    (out / "extraction.json").write_text(json.dumps(dict(device=device, dtype=str(dtype),
        torch=str(torch.__version__), t=0, noise_seeds=SEEDS, batch_size=32,
        holdout_selection_seed=SELECTION, weights_sha256=WEIGHTS, alpha_bar=float(scheduler.alphas_cumprod[0])),
        indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    run(parser.parse_args().out)
