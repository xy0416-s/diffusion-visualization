"""Read-only independent trajectory replay on one full U-Net batch of 32 roots."""
import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from intervene import HERE, BRANCH, DATA, WEIGHTS, WINDOW, SCHEDULE, Edit, check, read_roots, step, streams, train_directions


@torch.inference_mode()
def main(folder):
    device="mps" if torch.backends.mps.is_available() else "cpu"
    dtype=torch.float16 if device=="mps" else torch.float32
    torch.set_num_threads(2)
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",WEIGHTS)
    model,info=UNet2DModel.from_pretrained(str(DATA),local_files_only=True,torch_dtype=dtype,
                                            use_safetensors=True,output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(device)
    sch=DDPMScheduler.from_pretrained(str(DATA),local_files_only=True,variance_type="fixed_small")
    sch.set_timesteps(50)
    np.testing.assert_array_equal(sch.timesteps.numpy(),SCHEDULE)
    roots,x0=read_roots(BRANCH/"roots_t480.npz")
    vec,_=train_directions()
    with np.load(folder/"outputs.npz") as saved:
        ims=saved["images"]
        requests=((None,0,saved["baseline"][:32]), (0,-1,ims[0,1,0,:32]), (0,1,ims[0,1,1,:32]),
                  (1,1,ims[1,1,1,:32]))
        for vi,sg,expected in requests:
            x=torch.from_numpy(x0[:32].copy())
            noises=streams(885000+roots[:32])
            edit=Edit(vec[vi],sg) if vi is not None else None
            h=model.up_blocks[1].register_forward_hook(edit) if edit is not None else None
            try:
                for t in SCHEDULE[SCHEDULE.index(480):]:
                    if edit is not None:
                        edit.time=t
                    x=step(model,sch,x,t,noises,device,dtype)
            finally:
                if h:
                    h.remove()
            if edit is not None and edit.coverage!={t:32 for t in WINDOW}:
                raise ValueError("Wrong replay window")
            np.testing.assert_array_equal(x.numpy(),expected)
    print("Exact replay: 32 roots, four conditions, 128 archived endpoint images.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=HERE)
    main(p.parse_args().dir)
