"""Replay paired CIFAR-10 DDPM trajectories with signed up-block interventions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torch.nn.functional import adaptive_avg_pool2d, interpolate

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
BRANCH = HERE.parent / "反向分叉"
sys.path.insert(0, str(BRANCH))
from generate import DATA, WEIGHTS, check, digest, step, streams

SCHEDULE = list(range(980, -1, -20))
WINDOW = (140, 120, 100, 80)
SEEDS = (871, 872, 873)
NAMES = ("class_difference", "random_871", "random_872", "random_873")


def directions():
    with np.load(BASE / "results/split.npz") as split:
        ids, y, sizes = split["ids"], split["y"], split["sizes"]
    np.testing.assert_array_equal(sizes, [4000,1000,2000])
    n = int(sizes[0])
    with np.load(BASE / "results/ddpm_100.npz") as data:
        np.testing.assert_array_equal(data["ids"], ids)
        train = data["up"][:n].astype(np.float64)
    for c in (0, 8):
        np.testing.assert_equal((y[:n] == c).sum(), 400)
    direction = train[y[:n] == 8].mean(0) - train[y[:n] == 0].mean(0)
    vectors = [direction]
    for seed in SEEDS:
        vec = np.random.default_rng(seed).standard_normal(direction.shape)
        vectors.append(vec * (np.linalg.norm(direction) / np.linalg.norm(vec)))
    vectors = torch.from_numpy(np.stack(vectors).astype("float32")).reshape(4, 256, 2, 2)
    if not torch.isfinite(vectors).all() or not vectors[0].norm() > 0:
        raise ValueError("Invalid intervention vectors")
    return vectors


class Edit:
    def __init__(self, vector, sign):
        self.vector = vector
        self.sign = sign
        self.t = None
        self.calls = []
        self.lifted = None

    def __call__(self, module, args, output):
        if self.t not in WINDOW:
            return output
        if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[1] != 256:
            raise ValueError("Unexpected up-block output")
        if self.lifted is None:
            lifted = interpolate(self.vector[None], size=output.shape[-2:], mode="nearest")
            torch.testing.assert_close(adaptive_avg_pool2d(lifted, 2)[0], self.vector, rtol=1e-5, atol=1e-6)
            self.lifted = lifted.to(output.device, dtype=output.dtype)
        self.calls.append((self.t, len(output), *output.shape[1:]))
        return output + self.sign * self.lifted


@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    source = BRANCH / "roots_t140.npz"
    with np.load(source) as data:
        roots = data["roots"]
        np.testing.assert_array_equal(roots, np.arange(48))
        np.testing.assert_array_equal(data["steps"], SCHEDULE)
        np.testing.assert_equal(data["t"].item(), 140)
        states = torch.from_numpy(data["states"])
    if states.shape != (len(roots),3,32,32) or not torch.isfinite(states).all():
        raise ValueError("Invalid reverse states")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, use_safetensors=True,
                                              local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(device)
    scheduler = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    scheduler.set_timesteps(50)
    np.testing.assert_array_equal(scheduler.timesteps.numpy(), SCHEDULE)
    if scheduler.config.variance_type != "fixed_large":
        raise ValueError("Unexpected reverse scheduler")
    steps = SCHEDULE[SCHEDULE.index(140):]
    vectors = directions()
    seeds = 885000 + roots
    def replay(edit=None):
        x = states.clone()
        generators = streams(seeds)
        draws = []
        handle = model.up_blocks[1].register_forward_hook(edit) if edit else None
        try:
            for t in steps:
                if edit:
                    edit.t = t
                x = step(model, scheduler, x, t, generators, device, dtype)
                draws.append(hashlib.sha256(b"".join(g.get_state().numpy().tobytes() for g in generators)).hexdigest())
        finally:
            if handle:
                handle.remove()
        if not torch.isfinite(x).all() or x.abs().max() > 1.00001:
            raise ValueError("Invalid final images")
        if edit:
            for t in WINDOW:
                np.testing.assert_equal(sum(row[1] for row in edit.calls if row[0] == t), len(roots))
        return x, draws
    print("Starting paired suffix on", device, dtype, flush=True)
    baseline, draws = replay()
    zero_hook = Edit(vectors[0], 0)
    zero, trace = replay(zero_hook)
    if not torch.equal(baseline, zero) or trace != draws:
        raise RuntimeError("Zero intervention changed a baseline image or noise stream")
    images = []
    for name, vec in zip(NAMES, vectors, strict=True):
        endpoints = []
        for sign in (-1, 1):
            x, trace = replay(Edit(vec, sign))
            if trace != draws:
                raise RuntimeError("Paired noise streams diverged")
            endpoints.append(x.numpy())
        images.append(endpoints)
        print(name, flush=True)
    archive = out/"outputs.npz"
    np.savez_compressed(archive, images=np.asarray(images), baseline=baseline.numpy(), zero=zero.numpy(),
                        vectors=vectors.numpy(), roots=roots, suffix_seeds=seeds,
                        names=NAMES, signs=[-1,1], window=WINDOW)
    meta = dict(checkpoint_sha256=WEIGHTS, roots_sha256=digest(source), output_sha256=digest(archive),
                inputs={p.name:digest(p) for p in [BASE/"results/ddpm_100.npz", BASE/"results/split.npz",
                         DATA/"scheduler_config.json", DATA/"config.json", BRANCH/"generate.py",
                         HERE/"intervene.py", HERE/"固定方案.md"]},
                device=device, dtype=str(dtype), torch=str(torch.__version__), diffusers=diffusers.__version__,
                remaining_steps=steps, window=WINDOW, native_shape=list(zero_hook.calls[0][2:]),
                forward_counts_per_t={t:sum(row[1] for row in zero_hook.calls if row[0]==t) for t in WINDOW},
                noise_state_sha256_after_each_step=draws, direction_l2=vectors.flatten(1).norm(dim=1).tolist(),
                zero_equals_baseline=bool(torch.equal(baseline, zero)))
    (out/"sampling.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    run(parser.parse_args().out)
