"""Extract up_blocks[1] at t=100 with three independently initialized U-Nets."""
import hashlib
import json
import platform
from pathlib import Path

import diffusers
import numpy as np
import sklearn
import torch
from diffusers import UNet2DModel
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn.functional import adaptive_avg_pool2d

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SIZES = (4000, 1000, 2000)
SEEDS = (701, 702, 703)
PCA_SEED = 42


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def state_hash(net):
    h = hashlib.sha256()
    for key, tensor in net.state_dict().items():
        h.update(key.encode() + b"\0")
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def input_data():
    with np.load(BASE / "results" / "split.npz") as data:
        ids, y = data["ids"], data["y"]
        np.testing.assert_array_equal(data["sizes"], SIZES)
    with np.load(BASE / "results" / "ddpm_100.npz") as data:
        np.testing.assert_array_equal(data["ids"], ids)
        noisy = data["pixels"].reshape(-1, 3, 32, 32)
    if noisy.shape != (sum(SIZES), 3, 32, 32) or not np.isfinite(noisy).all():
        raise ValueError("Invalid cached noisy pixels")
    return torch.from_numpy(noisy), ids, y


@torch.inference_mode()
def extract(noisy, config, seed, device, dtype):
    torch.manual_seed(seed)
    net = UNet2DModel.from_config(config).eval()
    digest = state_hash(net)
    count = sum(p.numel() for p in net.parameters())
    net.to(device, dtype=dtype)
    parts = []

    def collect(_module, _inputs, h):
        parts.append(adaptive_avg_pool2d(h.float(), (2, 2)).flatten(1).cpu())

    handle = net.up_blocks[1].register_forward_hook(collect)
    try:
        for batch in noisy.split(32):
            net(batch.to(device, dtype=dtype), 100)
    finally:
        handle.remove()
    x = torch.cat(parts).numpy()
    if x.shape != (len(noisy), 1024) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected up-block features: {x.shape}")
    return x, digest, count


def main():
    archived = json.loads((BASE / "results" / "ddpm.json").read_text())["100"]
    device = archived["device"]
    dtype = {"torch.float16": torch.float16, "torch.float32": torch.float32}[archived["dtype"]]
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The archived comparison used MPS. Run with access to the same backend.")
    noisy, ids, y = input_data()
    config_path = BASE / "data" / "config.json"
    config = UNet2DModel.load_config(str(config_path))
    out = {"ids": ids, "y": y}
    meta = {
        "device": device, "dtype": str(dtype), "torch": str(torch.__version__),
        "diffusers": diffusers.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
        "platform": platform.platform(), "layer": "up_blocks[1]", "t": 100, "batch_size": 32,
        "pca_seed": PCA_SEED, "seeds": {}, "inputs_sha256": {
            str(p.relative_to(BASE)): sha256(p) for p in
            (config_path, BASE / "results/ddpm_100.npz", BASE / "results/split.npz",
             BASE / "requirements.lock.txt", Path(__file__).resolve())
        },
    }
    for seed in SEEDS:
        print(f"Random U-Net seed {seed} on {device} {dtype}", flush=True)
        x, digest, count = extract(noisy, config, seed, device, dtype)
        pca = PCA(64, svd_solver="randomized", random_state=PCA_SEED).fit(x[:SIZES[0]])
        projected = pca.transform(x)
        z = StandardScaler().fit(projected[:SIZES[0]]).transform(projected)
        out[f"random_{seed}"] = np.ascontiguousarray(z, dtype=np.float32)
        meta["seeds"][str(seed)] = {"state_sha256": digest, "n_parameters": count,
                                    "pca_variance": float(pca.explained_variance_ratio_.sum())}
    np.savez(HERE / "random64.npz", **out)
    meta["output_sha256"] = sha256(HERE / "random64.npz")
    (HERE / "random_features.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Saved three sets of 7000 features", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
