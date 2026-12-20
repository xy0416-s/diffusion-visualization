"""Paired DDPM variance audit and stochastic branches, with offline model weights."""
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
OLD = BASE / "笔记改进" / "反向分叉"
sys.path.insert(0, str(OLD))
from generate import DATA, WEIGHTS, check, digest, step, streams

N, B = 64, 4
TIMES = (800, 480, 200, 60)
ROOT_SEEDS = 813000 + np.arange(N)
SETTINGS = {"small50": (50, "fixed_small"), "large50": (50, "fixed_large"),
            "native1000": (1000, "fixed_large")}


def scheduler(steps, variance):
    original = DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    if original.config.variance_type != "fixed_large":
        raise ValueError("Unexpected model scheduler configuration")
    sched = DDPMScheduler.from_config(original.config, variance_type=variance)
    sched.set_timesteps(steps)
    expected = list(range(1000 - 1000 // steps, -1, -(1000 // steps)))
    if sched.timesteps.tolist() != expected or sched.config.variance_type != variance:
        raise ValueError("Unexpected sampling grid/variance")
    return sched


def initial():
    generators = streams(ROOT_SEEDS)
    states = torch.stack([torch.randn((3,32,32), generator=g) for g in generators])
    return states, generators


def rng_hash(gens):
    return hashlib.sha256(b"".join(g.get_state().numpy().tobytes() for g in gens)).hexdigest()


def save(path, **data):
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".part").replace(path)


def generate_roots(model, device, dtype, setting, out):
    count, variance = SETTINGS[setting]
    sched = scheduler(count, variance)
    ts = sched.timesteps.tolist()
    x, gens = initial()
    first = x.clone()
    snapshots, rng = {}, []
    for index, t in enumerate(ts):
        if setting == "small50" and t in TIMES:
            snapshots[t] = x.clone()
            if t == 480:
                save(out/"roots_t480.npz", states=x.numpy(), roots=np.arange(N), t=t, steps=ts,
                     root_seed=ROOT_SEEDS, dtype=str(x.numpy().dtype), variance_type=variance)
        x = step(model, sched, x, t, gens, device, dtype)
        rng.append(rng_hash(gens))
        if index % 100 == 0:
            print(setting,index,flush=True)
    if not torch.isfinite(x).all() or x.abs().max() > 1.001:
        raise ValueError("Invalid final value")
    save(out/(setting+".npz"), initial=first.numpy(), roots=np.arange(N), root_seed=ROOT_SEEDS,
         steps=ts, final=x.numpy(), rng_trace=rng, variance_type=variance)
    if snapshots:
        save(out/"branch_states.npz", roots=np.arange(N), times=TIMES, steps=ts,
             states=torch.stack([snapshots[t] for t in TIMES]).numpy(), variance_type=variance)
    print("Finished", setting, flush=True)


def generate_branches(model, device, dtype, out):
    sched = scheduler(50,"fixed_small")
    ts = sched.timesteps.tolist()
    with np.load(out/"branch_states.npz") as f:
        np.testing.assert_array_equal(f["times"], TIMES)
        np.testing.assert_array_equal(f["steps"], ts)
        states = torch.from_numpy(f["states"])
    finals, starts, branch_seed = [], [], []
    for i, t in enumerate(TIMES):
        seeds = 824000 + 1000*i + np.arange(N*B)
        gens = streams(seeds)
        x = states[i].repeat_interleave(B, dim=0)
        for s in ts[ts.index(t):]:
            x = step(model, sched, x, s, gens, device, dtype)
            if s == t:
                starts.append(x.reshape(N, B, 3, 32, 32).numpy())
        finals.append(x.reshape(N,B,3,32,32).numpy())
        branch_seed.append(seeds.reshape(N,B))
        print("Finished fork",t,flush=True)
    save(out/"branches.npz", final=np.stack(finals), first_step=np.stack(starts),
         times=TIMES, roots=np.arange(N), branch_seed=np.stack(branch_seed))


@torch.inference_mode()
def run(out, which):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device=="mps" else torch.float32
    check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, local_files_only=True,
        use_safetensors=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.to(device).eval()
    for name in which:
        if name == "branches":
            generate_branches(model,device,dtype,out)
        else:
            generate_roots(model,device,dtype,name,out)
        meta = dict(stage=name, device=device, dtype=str(dtype), weights_sha256=WEIGHTS,
                    torch=str(torch.__version__), diffusers=diffusers.__version__, numpy=np.__version__,
                    root_generator="CPU per-root", sampling_source=digest(HERE/"sampling.py"),
                    dependencies={str(p.relative_to(BASE)):digest(p) for p in
                                  (OLD/"generate.py", DATA/"config.json", DATA/"scheduler_config.json",
                                   HERE/"固定方案.md")}, result_sha256=digest(out/(name+".npz")))
        (out/(name+".json")).write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--stages", nargs="+", choices=[*SETTINGS,"branches"],
                   default=["small50","large50","branches","native1000"])
    a=p.parse_args()
    run(a.out,a.stages)
