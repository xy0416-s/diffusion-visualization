"""Prospective 50-step fixed-small CIFAR intervention sweep from matched t=480 roots."""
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
BRANCH = HERE.parent / "分叉与采样"
OLD_B = BASE / "笔记改进" / "反向分叉"
OLD_C = BASE / "笔记改进" / "生成干预"
sys.path.insert(0, str(OLD_B))
from generate import DATA, WEIGHTS, check, digest, step, streams

SCHEDULE = tuple(range(980, -1, -20))
WINDOW = tuple(range(480, 199, -20))
DOSES = (.5, 1., 2.)
NAMES = ("ship_minus_plane", "random_871", "random_872", "random_873")
NROOTS = 64


def train_directions():
    with np.load(BASE/"results/split.npz") as split:
        ids = split["ids"]
        np.testing.assert_array_equal(split["sizes"], [4000,1000,2000])
        y = split["y"][:4000]
    with np.load(BASE/"results/ddpm_100.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], ids)
        x = cache["up"][:4000].astype(np.float64)
    for label in (0,8):
        np.testing.assert_equal(np.count_nonzero(y == label), 400)
    candidate = x[y == 8].mean(0) - x[y == 0].mean(0)
    norm = np.linalg.norm(candidate)
    vectors = [candidate]
    for s in (871,872,873):
        v = np.random.default_rng(s).standard_normal(candidate.shape)
        vectors.append(v * (norm/np.linalg.norm(v)))
    unit = candidate / norm
    def spread(x):
        proj = x @ unit
        pooled_sd = np.sqrt((proj[y==0].var(ddof=1) + proj[y==8].var(ddof=1))/2)
        return dict(all_sd=float(proj.std(ddof=1)), pooled_target_within_sd=float(pooled_sd),
                    one_dose_in_all_sd=float(norm/proj.std(ddof=1)),
                    one_dose_in_within_sd=float(norm/pooled_sd))
    scale = {"t100": spread(x)}
    with np.load(BASE/"results/ddpm_300.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], ids)
        scale["t300"] = spread(cache["up"][:4000].astype(np.float64))
    vectors = np.asarray(vectors,dtype=np.float32).reshape(4,256,2,2)
    with np.load(OLD_C/"outputs.npz") as legacy:
        np.testing.assert_array_equal(vectors, legacy["vectors"])
    return vectors, scale


def read_roots(path):
    with np.load(path) as data:
        roots, states = data["roots"], data["states"]
        np.testing.assert_array_equal(roots, np.arange(NROOTS))
        np.testing.assert_array_equal(data["root_seed"], roots + 813000)
        np.testing.assert_array_equal(data["steps"], SCHEDULE)
        np.testing.assert_equal(data["t"].item(), 480)
        np.testing.assert_equal(data["variance_type"].item(), "fixed_small")
    if states.shape != (NROOTS,3,32,32) or states.dtype != np.float32 or not np.isfinite(states).all():
        raise ValueError("Unexpected shape or dtype of the actual reverse states")
    return roots, states


class Edit:
    def __init__(self, vec, dose):
        self.vec = torch.from_numpy(vec)[None]
        self.dose = dose
        self.time = None
        self.coverage = {}
        self.field = None

    def __call__(self, _module, _inputs, output):
        if self.time not in WINDOW:
            return output
        if output.shape[1:] != (256,16,16):
            raise ValueError(f"Unexpected up-block activation shape: {tuple(output.shape)}")
        if self.field is None:
            field = interpolate(self.vec, size=output.shape[-2:], mode="nearest")
            torch.testing.assert_close(adaptive_avg_pool2d(field,2), self.vec, rtol=1e-5, atol=1e-6)
            self.field = field.to(output.device, dtype=output.dtype)
        self.coverage[self.time] = self.coverage.get(self.time, 0) + len(output)
        return output + self.dose * self.field


@torch.inference_mode()
def run(out, rootfile):
    roots, start = read_roots(rootfile)
    vectors, dose_scale = train_directions()
    suffix = SCHEDULE[SCHEDULE.index(480):]
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, local_files_only=True,
                                              output_loading_info=True, use_safetensors=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(device)
    scheduler = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True, variance_type="fixed_small")
    scheduler.set_timesteps(50)
    np.testing.assert_array_equal(scheduler.timesteps.numpy(), SCHEDULE)
    if scheduler.config.variance_type != "fixed_small" or scheduler.variance_type != "fixed_small":
        raise ValueError("Incorrect variance control")
    seeds = 885000 + roots
    def replay(edit=None):
        x = torch.from_numpy(start.copy())
        generators = streams(seeds)
        trace = []
        handle = model.up_blocks[1].register_forward_hook(edit) if edit else None
        try:
            for t in suffix:
                if edit is not None:
                    edit.time = t
                x = step(model, scheduler, x, t, generators, device, dtype)
                raw = b"".join(g.get_state().numpy().tobytes() for g in generators)
                trace.append(hashlib.sha256(raw).hexdigest())
        finally:
            if handle:
                handle.remove()
        if not torch.isfinite(x).all() or x.abs().max() > 1.00001:
            raise ValueError("Invalid final images")
        if edit is not None and edit.coverage != {t: NROOTS for t in WINDOW}:
            raise ValueError("Intervention window or coverage differs")
        return x.numpy(), trace

    print(f"Starting on {device} ({dtype})", flush=True)
    base, trace = replay()
    zero, trace_zero = replay(Edit(vectors[0], 0))
    np.testing.assert_array_equal(base, zero)
    if trace_zero != trace:
        raise ValueError("Zero replay consumed different random noise")
    images = np.empty((4,3,2,*base.shape), dtype=np.float32)
    for i, name in enumerate(NAMES):
        for j, dose in enumerate(DOSES):
            for k, sign in enumerate((-1,1)):
                images[i,j,k], trace_edited = replay(Edit(vectors[i], sign * dose))
                if trace_edited != trace:
                    raise ValueError("Paired post-root innovations diverged")
            print(f"Finished {name} dose {dose}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    archive = out/"outputs.npz"
    np.savez_compressed(archive, images=images, baseline=base, zero=zero, vectors=vectors,
                        roots=roots, suffix_seeds=seeds, names=NAMES, doses=DOSES, signs=[-1,1], window=WINDOW)
    inputs = [BASE/"results/split.npz", BASE/"results/ddpm_100.npz", BASE/"results/ddpm_300.npz",
              DATA/"config.json", DATA/"scheduler_config.json", OLD_B/"generate.py", rootfile]
    manifest = dict(weights=WEIGHTS, torch=str(torch.__version__),diffusers=diffusers.__version__,
                    device=device, dtype=str(dtype), steps=SCHEDULE, window=WINDOW, variance_type=scheduler.variance_type,
                    sources={p.name:digest(p) for p in inputs}, protocol_sha256=digest(HERE/"固定方案.md"),
                    script_sha256=digest(Path(__file__)), output_sha256=digest(archive), seeds=seeds.tolist(),
                    direction_norm=np.linalg.norm(vectors.reshape(4,-1).astype(float),axis=1).tolist(),
                    dose_scale=dose_scale, zero_equals_base=True, noise_digests=trace,
                    n_forward_images_per_step_per_condition=NROOTS, n_root_conditions=26)
    (out/"sampling.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Saved 26 conditions × {NROOTS} roots", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--roots", type=Path, default=BRANCH/"roots_t480.npz")
    args = cli.parse_args()
    run(args.out, args.roots)
