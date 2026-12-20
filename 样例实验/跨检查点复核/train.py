"""Train two independent EMA networks with the archived toy-DDPM recipe and data."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ckpt_plot_cache")
from threadpoolctl import threadpool_limits
import torch
from diffusion import Schedule, TinyDenoiser
from run_demo import source_hashes, train_denoiser
from shape_data import dataset_sha256, load_splits, split_arrays

P = json.loads((HERE / "protocol.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    for name, digest in P["source_sha256"].items():
        if sha(BASE / name) != digest:
            warnings.warn(f"Source fingerprint changed for {name}; check arithmetic with --verify.", stacklevel=2)
    splits = load_splits(BASE / "results")
    if dataset_sha256(splits) != P["dataset_sha256"]:
        raise ValueError("training split changed")
    if sha(BASE / "results/checkpoint.pt") != P["reference_checkpoint_sha256"]:
        raise ValueError("reference checkpoint changed")
    return split_arrays(splits)


def checkpoint(seed):
    if seed == P["reference_seed"]:
        return BASE / "results/checkpoint.pt"
    return HERE / f"seed_{seed}/checkpoint.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=P["new_training_seeds"], required=True)
    a = ap.parse_args()
    data = inputs()
    out = checkpoint(a.seed).parent
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    cfg = dict(torch.load(checkpoint(P["reference_seed"]), weights_only=True)["config"])
    cfg.update(seed=a.seed, train_steps=P["training_steps"], data_seed=P["reference_seed"])
    net = TinyDenoiser(cfg["side"], cfg["width"])
    with threadpool_limits(limits=2):
        train_denoiser(net, copy.deepcopy(net).eval(), Schedule(cfg["diffusion_steps"]),
                       data["train_images"], data["validation_images"], cfg, out,
                       source_hashes())


if __name__ == "__main__":
    main()
