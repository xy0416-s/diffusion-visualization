"""Replay a shared correct-sampler suffix in the original short/late intervention window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from intervene import (HERE, BRANCH, DATA, WEIGHTS, SCHEDULE, NROOTS, NAMES, Edit, read_roots,
                       train_directions, streams, check, digest, step)

LATE = (140,120,100,80)


@torch.inference_mode()
def run(out):
    out.mkdir(exist_ok=True, parents=True)
    roots, x0 = read_roots(BRANCH/"roots_t480.npz")
    vectors, _ = train_directions()
    seeds = 885000 + roots
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device=="mps" else torch.float32
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA),local_files_only=True,torch_dtype=dtype,
                                              use_safetensors=True,output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(device)
    sch=DDPMScheduler.from_pretrained(str(DATA),local_files_only=True,variance_type="fixed_small")
    sch.set_timesteps(50)
    np.testing.assert_array_equal(sch.timesteps.numpy(),SCHEDULE)
    if sch.variance_type != "fixed_small":
        raise ValueError("Wrong reverse variance")
    gens=streams(seeds)
    x=torch.from_numpy(x0.copy())
    for t in range(480,140,-20):
        x=step(model,sch,x,t,gens,device,dtype)
    states=[g.get_state().clone() for g in gens]
    # The hook applies a fixed field from t=140 to t=80. Route the dose through
    # the same layer and interpolation as the early run, with an explicit window.
    class LateEdit(Edit):
        def __call__(self,module,args,output):
            if self.time not in LATE:
                return output
            if tuple(output.shape[1:]) != (256,16,16):
                raise ValueError("Wrong activation grid")
            if self.field is None:
                field=torch.nn.functional.interpolate(self.vec,size=output.shape[-2:],mode="nearest")
                torch.testing.assert_close(torch.nn.functional.adaptive_avg_pool2d(field,2),self.vec,rtol=1e-5,atol=1e-6)
                self.field=field.to(device=output.device,dtype=output.dtype)
            self.coverage[self.time]=self.coverage.get(self.time,0)+len(output)
            return output+self.dose*self.field
    def suffix(edit=None):
        y=x.clone()
        gs=streams(seeds)
        for gen, state in zip(gs,states,strict=True):
            gen.set_state(state)
        trace=[]
        h=model.up_blocks[1].register_forward_hook(edit) if edit else None
        try:
            for t in range(140,-1,-20):
                if edit:
                    edit.time=t
                y=step(model,sch,y,t,gs,device,dtype)
                trace.append(hashlib.sha256(b"".join(g.get_state().numpy().tobytes() for g in gs)).hexdigest())
        finally:
            if h:
                h.remove()
        if edit and edit.coverage!={t:NROOTS for t in LATE}:
            raise ValueError("Late-window coverage differs")
        return y.numpy(),trace
    unedited,expected=suffix()
    zero,zero_trace=suffix(LateEdit(vectors[0],0.))
    np.testing.assert_array_equal(zero,unedited)
    if expected!=zero_trace:
        raise ValueError("Zero-hook random state differs")
    images=[]
    for name,vec in zip(NAMES,vectors,strict=True):
        ends=[]
        for sign in (-1.,1.):
            a,trace=suffix(LateEdit(vec,sign))
            if expected!=trace or not np.isfinite(a).all():
                raise ValueError("Late-window pairing failed")
            ends.append(a)
        images.append(ends)
        print("Late",name,flush=True)
    np.savez_compressed(out/"late_outputs.npz",images=images,baseline=unedited,zero=zero,states_t140=x.numpy(),
                        rng_state=np.stack([g.numpy() for g in states]),roots=roots,window=LATE,
                        names=NAMES,signs=[-1,1],doses=[1.0])
    metadata=dict(steps=SCHEDULE,window=LATE,variance_type=sch.variance_type, noise_digests=expected,
                  roots_sha256=digest(BRANCH/"roots_t480.npz"), weights=WEIGHTS, device=device,
                  output_sha256=digest(out/"late_outputs.npz"), suffix_seeds=seeds.tolist())
    (out/"late_sampling.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    run(p.parse_args().out)
