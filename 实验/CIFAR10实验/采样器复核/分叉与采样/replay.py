"""Replay the first 32 corrected roots and one full 32-image branch batch."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from diffusers import UNet2DModel
from sampling import B, DATA, HERE, ROOT_SEEDS, WEIGHTS, check, scheduler, step, streams


@torch.inference_mode()
def replay(folder):
    torch.set_num_threads(2)
    meta=json.loads((folder/"small50.json").read_text())
    device="mps" if torch.backends.mps.is_available() else "cpu"
    dtype=torch.float16 if device=="mps" else torch.float32
    if (meta["device"],meta["dtype"])!=(device,str(dtype)):
        raise ValueError("Exact neural replay requires the same device and precision as the published run.")
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",WEIGHTS)
    model=UNet2DModel.from_pretrained(str(DATA),torch_dtype=dtype,local_files_only=True,
                                      use_safetensors=True,low_cpu_mem_usage=False).to(device).eval()
    sc=scheduler(50,"fixed_small")
    gen=streams(ROOT_SEEDS[:32])
    x=torch.stack([torch.randn((3,32,32),generator=g) for g in gen])
    with np.load(folder/"branch_states.npz") as states:
        saved=dict(zip(states["times"],states["states"]))
    for t in sc.timesteps.tolist():
        if t in saved:
            np.testing.assert_array_equal(x.numpy(),saved[t][:32])
        x=step(model,sc,x,t,gen,device,dtype)
    with np.load(folder/"small50.npz") as root:
        np.testing.assert_array_equal(x.numpy(),root["final"][:32])
    with np.load(folder/"branches.npz") as branch:
        i=2
        t=int(branch["times"][i])
        gen=streams(branch["branch_seed"][i,:8].ravel())
        x=torch.from_numpy(saved[t][:8]).repeat_interleave(B,dim=0)
        for s in sc.timesteps.tolist()[sc.timesteps.tolist().index(t):]:
            x=step(model,sc,x,s,gen,device,dtype)
            if s==t:
                np.testing.assert_array_equal(x.numpy(),branch["first_step"][i,:8].reshape(x.shape))
        np.testing.assert_array_equal(x.numpy(),branch["final"][i,:8].reshape(x.shape))
    print("Exact replay: 32 roots at four states plus their 32 final images, 32 branch first steps and final images.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--dir",type=Path,default=HERE)
    replay(cli.parse_args().dir)
