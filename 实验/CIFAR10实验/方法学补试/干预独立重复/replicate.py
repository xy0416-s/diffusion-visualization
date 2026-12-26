"""Run a new root pool for the frozen intervention protocol (local weights only)."""
import argparse
import json
import sys
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import UNet2DModel

HERE = Path(__file__).resolve().parent
CIFAR = HERE.parents[1]
OLD = CIFAR / "采样器复核"
sys.path.insert(0, str(OLD / "目标富集"))
from conditional import (DATA, OLD_B, SCORER_HASH, WEIGHTS, WINDOW, Edit, ImageCNN,
                         check, digest, rng_hash, scheduler, select, step, streams,
                         train_directions)


def old_probs(images):
    model = ImageCNN()
    model.load_state_dict(torch.load(OLD_B/"cnn.pt", weights_only=True, map_location="cpu"))
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).softmax(1) for batch in torch.from_numpy(images).split(64)]).numpy()


def cohorts(prob):
    return select(prob), np.arange(64)


def group_seeds(protocol):
    roots = np.arange(protocol["pool_size"], dtype=np.int64)
    first, second = [roots + protocol[k] for k in ("origin_seed_base", "suffix_seed_base")]
    used = np.concatenate((first, second))
    assert len(np.unique(used)) == len(used)
    # Cross-check both the prior enriched pool and all archived root/suffix streams of B/C.
    prior = [(OLD/"目标富集/results.npz", ("root_seeds", "suffix_seeds")),
             (OLD/"生成干预/outputs.npz", ("suffix_seeds",)),
             (OLD/"分叉与采样/roots_t480.npz", ("root_seed",)),
             (OLD/"分叉与采样/branches.npz", ("branch_seed",))]
    for path, keys in prior:
        with np.load(path) as old:
            for key in keys:
                if np.intersect1d(used, old[key]).size:
                    raise ValueError(f"Duplicate trajectory seed in {path.name}/{key}")
    return roots, first, second


def savejson(name, obj):
    (HERE/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


@torch.inference_mode()
def generate(require_mps=False):
    protocol_path = HERE/"protocol.json"
    locked_hash = digest(protocol_path)
    plan = json.loads(protocol_path.read_text())
    roots, origin, suffix = group_seeds(plan)
    blackbox = OLD_B/"cnn.pt"
    check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    torch.set_num_threads(2)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if require_mps and dev != "mps":
        raise RuntimeError("MPS unavailable")
    dtype = torch.float16 if dev == "mps" else torch.float32
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, use_safetensors=True,
                                              local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(dev)
    sched = scheduler(50, "fixed_small")
    ts = sched.timesteps.tolist()
    pos = ts.index(480)
    gs = streams(origin)
    x = torch.stack([torch.randn((3,32,32), generator=g) for g in gs])
    for t in ts[:pos]:
        x = step(model, sched, x, t, gs, dev, dtype)
    print("All 256 independent t=480 states generated", flush=True)

    def finish(ids, edit=None):
        # Keep identical 32-image model batch shapes for each paired replay.
        pad = (-len(ids)) % 32
        ii = np.pad(ids, (0, pad), mode="edge")
        state, generators = x[ii].clone(), streams(suffix[ii])
        trace = []
        hook = model.up_blocks[1].register_forward_hook(edit) if edit is not None else None
        try:
            for t in ts[pos:]:
                if edit is not None:
                    edit.time = t
                state = step(model, sched, state, t, generators, dev, dtype)
                trace.append(rng_hash(generators[:len(ids)]))
        finally:
            if hook is not None:
                hook.remove()
        if edit is not None and edit.coverage != {t: len(ii) for t in WINDOW}:
            raise ValueError("Intervention coverage mismatch")
        arr = state[:len(ids)].numpy()
        if not np.isfinite(arr).all() or np.abs(arr).max() > 1.00001:
            raise ValueError("Invalid images")
        return arr, trace

    neutral, _ = finish(roots)
    selector = old_probs(neutral)
    selected, unselected = cohorts(selector)
    ids = np.union1d(selected, unselected)
    savejson("selection_lock.json", dict(protocol=locked_hash, selected=selected.tolist(),
             unselected=unselected.tolist(), origin_seed_selected=origin[selected].tolist(),
             stored_before_direction_or_edit=True))
    print("Screen locked, edited union of", len(ids), "roots", flush=True)
    vecs, _ = train_directions()
    zero, trace = finish(ids, Edit(vecs[0], 0))
    np.testing.assert_array_equal(zero, neutral[ids])
    edits = []
    for d in range(4):
        endpoints = []
        for sign in (-1, 1):
            img, trace2 = finish(ids, Edit(vecs[d], sign))
            if trace2 != trace:
                raise ValueError("Paired root RNG streams changed")
            endpoints.append(img)
        edits.append(endpoints)
        print("Finished both endpoints of direction", d, flush=True)
    if digest(protocol_path) != locked_hash:
        raise ValueError("Protocol changed after generation began")
    archive = HERE/"trajectories.npz"
    with archive.with_suffix(".part").open("wb") as file:
        np.savez_compressed(file, roots=roots, origin=origin, suffix=suffix, neutral=neutral,
                            selected=selected, unselected=unselected, union=ids, selection_probs=selector,
                            states=x[ids].numpy(), zero=zero, edited=edits, vectors=vecs)
    archive.with_suffix(".part").replace(archive)
    inputs = [OLD/"目标富集/conditional.py", OLD/"生成干预/intervene.py",
              OLD/"分叉与采样/sampling.py", OLD_B/"generate.py", OLD_B/"evaluator.py",
              OLD/"评价器/score.py", DATA/"config.json", DATA/"scheduler_config.json",
              CIFAR/"results/split.npz", CIFAR/"results/ddpm_100.npz"]
    savejson("run.json", dict(protocol_sha256=locked_hash, selection_lock_sha256=digest(HERE/"selection_lock.json"),
        archive_sha256=digest(archive), generator_sha256=digest(Path(__file__)), torch=str(torch.__version__),
        diffusers=diffusers.__version__, device=dev, dtype=str(dtype), weights=WEIGHTS,
        selection_weights=digest(blackbox), evaluator_weights=SCORER_HASH,
        steps=ts, window=WINDOW, dose=1, variance=sched.config.variance_type,
        inputs={str(p.relative_to(CIFAR)):digest(p) for p in inputs},
        trace=trace, zero_equals_neutral=True, paired_suffix=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--require-mps", action="store_true")
    generate(cli.parse_args().require_mps)
