"""Fork real DDPM trajectories at four prespecified model timesteps."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from features import DATA, check

N, B, TIMES = 48, 4, (800, 480, 200, 60)
WEIGHTS = "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def streams(seeds):
    return [torch.Generator(device="cpu").manual_seed(int(n)) for n in seeds]


def step(model, scheduler, state, t, generators, device, dtype):
    chunks = [model(batch.to(device=device, dtype=dtype), t).sample.float().cpu() for batch in state.split(32)]
    epsilon = torch.cat(chunks)
    return scheduler.step(epsilon, t, state, generator=generators).prev_sample


@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    check(DATA / "diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, local_files_only=True,
                                               output_loading_info=True, use_safetensors=True)
    if any(info.values()):
        raise ValueError(info)
    model.to(device).eval()
    scheduler = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    scheduler.set_timesteps(50)
    steps = scheduler.timesteps.tolist()
    if steps != list(range(980, -1, -20)) or scheduler.config.variance_type != "fixed_large":
        raise ValueError("Unexpected DDPM schedule")
    seeds = np.arange(N) + 813000
    root_gens = streams(seeds)
    x = torch.stack([torch.randn((3, 32, 32), generator=g) for g in root_gens])
    initial = x.clone()
    snapshots = {}
    print(device, dtype, steps, flush=True)
    for t in steps:
        if t == 140:
            np.savez_compressed(out / "roots_t140.npz", states=x.numpy(), roots=np.arange(N), t=t, steps=steps,
                                root_seed=seeds, dtype=str(x.numpy().dtype))
            print("Saved shared t=140 state", flush=True)
        if t in TIMES:
            snapshots[t] = x.clone()
        x = step(model, scheduler, x, t, root_gens, device, dtype)
    state, root_final = torch.stack([snapshots[t] for t in TIMES]), x
    all_final, all_seeds, first = [], [], []
    for i, t in enumerate(TIMES):
        seed = 824000 + 1000*i + np.arange(N*B)
        generators = streams(seed)
        x = snapshots[t].repeat_interleave(B, dim=0)
        for s in steps[steps.index(t):]:
            x = step(model, scheduler, x, s, generators, device, dtype)
            if s == t:
                first.append(x.reshape(N, B, 3, 32, 32).clone())
        all_final.append(x.reshape(N, B, 3, 32, 32))
        all_seeds.append(seed.reshape(N, B))
        print("Finished branches at", t, flush=True)
    final = torch.stack(all_final)
    if not torch.isfinite(final).all() or final.abs().max() > 1.001:
        raise ValueError("Invalid final image range")
    np.savez_compressed(out / "paths.npz", times=TIMES, steps=steps, roots=np.arange(N),
                        root_seed=seeds, branch_seed=np.stack(all_seeds), initial=initial.numpy(),
                        states=state.numpy(), root_final=root_final.numpy(), first_step=torch.stack(first).numpy(),
                        final=final.numpy())
    metadata = dict(checkpoint_sha256=WEIGHTS, device=device, dtype=str(dtype), scheduler_dtype="torch.float32",
                    torch=str(torch.__version__), diffusers=diffusers.__version__, numpy=np.__version__,
                    scheduler=dict(scheduler.config), steps=steps, steps_remaining=[1+t//20 for t in TIMES],
                    root_seed_base=813000, branch_seed_base=824000, n_roots=N, branches=B,
                    sources={p.name:digest(p) for p in [DATA/"config.json", DATA/"scheduler_config.json",
                                                        HERE/"固定方案.md", HERE/"generate.py"]},
                    paths_sha256=digest(out/"paths.npz"))
    (out / "sampling.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    run(parser.parse_args().out)
