"""Extract paired CIFAR-10 representations from a frozen DDPM."""
from pathlib import Path
import hashlib
import json
import tarfile
import time

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42
TIMES = (100, 0, 300, 600, 900)
SIZES = (4000, 1000, 2000)
LAYERS = ("pixels", "down", "mid", "up")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def check(path, method, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, method).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def dataset():
    archive = DATA / "cifar-10-binary.tar.gz"
    check(archive, "md5", "c32a1d4ab5d03f1284b67883e8d87530")
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    with tarfile.open(archive) as f:
        batches = {}
        for member in f:
            name = Path(member.name).stem
            if name in names and member.isfile():
                raw = f.extractfile(member).read()
                batches[name] = np.frombuffer(raw, np.uint8).reshape(10000, 3073)
    data = np.concatenate([batches[name] for name in names])
    labels = data[:, 0].astype(np.int64)
    images = data[:, 1:].reshape(-1, 3, 32, 32)
    # Deduplicate across splits before drawing the balanced samples. Prioritize test.
    rng = np.random.default_rng(SEED)
    used = set()
    groups = []
    for start, stop in [(50000, 60000), (0, 50000)]:
        group = [[] for _ in range(10)]
        for i in rng.permutation(np.arange(start, stop)):
            digest = hashlib.sha256(images[i]).digest()
            if digest not in used:
                group[labels[i]].append(i)
                used.add(digest)
        groups.append(group)
    test, train = groups
    a, b, c = (n // 10 for n in SIZES)
    ids = np.concatenate([rng.permutation(np.concatenate([row[lo:hi] for row in group]))
                          for group, lo, hi in [(train, 0, a), (train, a, a+b), (test, 0, c)]])
    y = labels[ids]
    assert len(ids) == sum(SIZES)
    for split in np.split(y, np.cumsum(SIZES)[:-1]):
        assert (np.bincount(split) == len(split) // 10).all()
    return torch.from_numpy(images[ids]).float() / 127.5 - 1, y, ids


@torch.inference_mode()
def extract():
    from diffusers import DDPMScheduler, UNet2DModel
    x, y, ids = dataset()
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256",
          "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f")
    net, info = UNet2DModel.from_pretrained(str(DATA), use_safetensors=True,
        local_files_only=True, output_loading_info=True, low_cpu_mem_usage=False)
    if any(info.values()):
        raise RuntimeError(info)
    dtype = torch.float16 if DEVICE == "mps" else torch.float32
    net.eval().to(DEVICE, dtype=dtype)
    scheduler = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    print("DDPM", DEVICE, dtype, sum(p.numel() for p in net.parameters()), flush=True)
    activations = {}

    def capture(name):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            activations[name] = adaptive_avg_pool2d(h.float(), (2, 2)).flatten(1)
        return hook

    net.down_blocks[1].register_forward_hook(capture("down"))
    net.mid_block.register_forward_hook(capture("mid"))
    net.up_blocks[1].register_forward_hook(capture("up"))
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(SEED + 1))
    np.savez(OUT / "split.npz", y=y, ids=ids, sizes=SIZES)
    stats = {}
    for t in TIMES:
        start = time.monotonic()
        noisy = scheduler.add_noise(x, noise, torch.tensor([t]))
        parts = {name: [] for name in LAYERS[1:]}
        error = []
        for i in range(0, len(x), 32):
            batch = noisy[i:i+32].to(DEVICE, dtype=dtype)
            prediction = net(batch, t).sample.float().cpu()
            error.append((prediction - noise[i:i+32]).square().mean((1, 2, 3)))
            for name in parts:
                parts[name].append(activations[name].cpu())
            if i % 1024 == 0:
                print(f"t={t} {i+len(batch)}/{len(x)} {time.monotonic()-start:.1f}s", flush=True)
        features = {k: torch.cat(v).numpy() for k, v in parts.items()}
        features["pixels"] = noisy.flatten(1).numpy()
        assert all(np.isfinite(z).all() for z in features.values())
        np.savez(OUT / f"ddpm_{t}.npz", **features, ids=ids)
        stats[t] = dict(alpha_bar=float(scheduler.alphas_cumprod[t]),
                        test_noise_mse=float(torch.cat(error)[-SIZES[2]:].mean()),
                        seconds=time.monotonic()-start, device=DEVICE, dtype=str(dtype))
        print(t, stats[t], flush=True)
        (OUT / "ddpm.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    extract()
