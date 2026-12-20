"""Numerical rerun of 32 preselected archived paths from original and suffix noise."""
import argparse
import json

import numpy as np
import torch
from diffusers import UNet2DModel

from replicate import (DATA, HERE, WEIGHTS, WINDOW, Edit, check, scheduler, step,
                       streams, train_directions)


@torch.inference_mode()
def replay(require_mps):
    torch.set_num_threads(2)
    manifest = json.loads((HERE/"run.json").read_text())
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if require_mps and dev != "mps":
        raise RuntimeError("MPS unavailable")
    dtype = torch.float16 if dev == "mps" else torch.float32
    if manifest["device"] != dev or manifest["dtype"] != str(dtype):
        raise ValueError("Exact trajectory replay needs the original device type and precision")
    check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    net = UNet2DModel.from_pretrained(str(DATA), local_files_only=True, torch_dtype=dtype,
                                       use_safetensors=True).eval().to(dev)
    sched = scheduler(50, "fixed_small")
    times = sched.timesteps.tolist()
    start = times.index(480)
    with np.load(HERE/"trajectories.npz") as f:
        ids = f["unselected"][:32]
        order = np.searchsorted(f["union"], ids)
        np.testing.assert_array_equal(ids,np.arange(32))
        np.testing.assert_array_equal(f["union"][order], ids)
        gen = streams(f["origin"][ids])
        x = torch.stack([torch.randn((3,32,32),generator=g) for g in gen])
        for t in times[:start]:
            x = step(net,sched,x,t,gen,dev,dtype)
        np.testing.assert_array_equal(x.numpy(),f["states"][order])
        vecs, _ = train_directions()
        suffix=f["suffix"][ids]
        saved=f["edited"]
        for cond, sign, expected in [(None,0,f["neutral"][ids]), (0,-1,saved[0,0,order]),
                                     (0,1,saved[0,1,order]), (1,1,saved[1,1,order])]:
            edit = None if cond is None else Edit(vecs[cond],sign)
            handle = None if edit is None else net.up_blocks[1].register_forward_hook(edit)
            g = streams(suffix)
            y=x.clone()
            try:
                for t in times[start:]:
                    if edit is not None:
                        edit.time=t
                    y=step(net,sched,y,t,g,dev,dtype)
            finally:
                if handle is not None:
                    handle.remove()
            np.testing.assert_array_equal(y.numpy(),expected)
            if edit is not None:
                assert edit.coverage == {t:len(ids) for t in WINDOW}
    print("Exact model replay passed: origins 0–31, 32 intermediate states, 32 neutral and 96 edited terminal images.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-mps",action="store_true")
    replay(parser.parse_args().require_mps)
