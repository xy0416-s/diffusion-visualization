"""Replay archived CIFAR reverse states with a norm-matched luminance edit."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from pathlib import Path

import diffusers
import numpy as np
import torch
from diffusers import UNet2DModel

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OLD = BASE / "采样器复核"
UNSEL = OLD / "生成干预"
BRANCH = OLD / "分叉与采样"
FIRST = OLD / "目标富集"
REPEAT = HERE.parent / "干预独立重复"
# The archived modules use absolute imports of the *archived* generate.py.
sys.path[:0] = [str(BASE/"笔记改进"/"反向分叉"), str(UNSEL), str(BRANCH)]
from intervene import Edit, SCHEDULE, WINDOW, read_roots
from sampling import DATA, WEIGHTS, check, digest, rng_hash, scheduler, step, streams

BATCHES = ("original", "first", "repeat")
DOSES = {"original": (.5, 1., 2.), "first": (1.,), "repeat": (1.,)}
SUFFIX = tuple(t for t in SCHEDULE if t <= 480)
SIGNS = (-1, 1)


@dataclass
class Roots:
    ids: np.ndarray
    states: np.ndarray
    origins: np.ndarray
    suffix: np.ndarray
    neutral: np.ndarray
    trace: list[str]
    sources: list[Path]


def read_json(path):
    return json.loads(path.read_text())


def paths(name):
    prefix = HERE / f"control_{name}"
    return prefix.with_suffix(".npz"), prefix.with_suffix(".json")


def load_roots(name):
    if name == "original":
        rootpath = BRANCH/"roots_t480.npz"
        previous = UNSEL/"outputs.npz"
        metadata = UNSEL/"sampling.json"
        meta = read_json(metadata)
        check(rootpath, "sha256", meta["sources"][rootpath.name])
        check(previous, "sha256", meta["output_sha256"])
        ids, states = read_roots(rootpath)
        origins = 813000 + ids
        with np.load(previous) as a:
            np.testing.assert_array_equal(ids,a["roots"])
            suffix, neutral = a["suffix_seeds"], a["baseline"]
            np.testing.assert_array_equal(suffix,885000+ids)
            np.testing.assert_array_equal(neutral,a["zero"])
        result = Roots(ids,states,origins,suffix,neutral,meta["noise_digests"],[previous,metadata,rootpath])
    elif name in ("first","repeat"):
        early = name == "first"
        previous = FIRST/"results.npz" if early else REPEAT/"trajectories.npz"
        metadata = FIRST/"provenance.json" if early else REPEAT/"run.json"
        meta=read_json(metadata)
        check(previous,"sha256",meta["archive_sha256"])
        with np.load(previous) as a:
            ids = a["selected" if early else "union"]
            origins = a["root_seeds" if early else "origin"][ids]
            suffix = a["suffix_seeds" if early else "suffix"][ids]
            states,neutral=a["states"],a["neutral"][ids]
            np.testing.assert_array_equal(neutral,a["zero"])
            np.testing.assert_array_equal(origins, (1861000 if early else 4509000) + ids)
            np.testing.assert_array_equal(suffix, (1961000 if early else 5509000) + ids)
            if not early:
                np.testing.assert_array_equal(ids,np.union1d(a["selected"],a["unselected"]))
        result=Roots(ids,states,origins,suffix,neutral,meta["common_trace" if early else "trace"],[previous,metadata])
    else:
        raise ValueError(f"Unknown cohort {name}")
    n={"original":64,"first":64,"repeat":114}[name]
    if len(np.unique(result.ids))!=n or len(result.ids)!=n or len(result.trace)!=len(SUFFIX):
        raise ValueError("Unexpected root membership or innovation trace")
    if result.states.shape!=(n,3,32,32) or result.states.dtype!=np.float32:
        raise ValueError("Invalid initial state")
    return result


def batch_indices(n):
    if n < 1:
        raise ValueError("Empty batch")
    # The archived repeat cohort padded to full UNet batches of 32.
    return np.pad(np.arange(n), (0,(-n)%32),mode="edge")


def sources_of(roots):
    sources = [*roots.sources, HERE/"protocol.json", HERE/"direction.npz", Path(__file__),
               DATA/"config.json", DATA/"scheduler_config.json", UNSEL/"intervene.py",
               BRANCH/"sampling.py", BASE/"笔记改进"/"反向分叉"/"generate.py"]
    return {str(p.relative_to(BASE)):digest(p) for p in sources}


def get_vec():
    with np.load(HERE/"direction.npz") as a:
        vec=a["vec"]
    if vec.shape!=(256,2,2) or vec.dtype!=np.float32 or not np.isfinite(vec).all():
        raise ValueError("Invalid direction")
    with np.load(UNSEL/"outputs.npz") as a:
        norm = np.linalg.norm(a["vectors"][0].astype(np.float64))
    np.testing.assert_allclose(np.linalg.norm(vec.astype(np.float64)),norm,rtol=1e-6,atol=1e-7)
    return vec


def model_inputs():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Archived matching requires the original Apple MPS fp16 environment")
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",WEIGHTS)
    torch.set_num_threads(2)
    net,info=UNet2DModel.from_pretrained(str(DATA), torch_dtype=torch.float16, use_safetensors=True,
                                          local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise RuntimeError(info)
    sched=scheduler(50, "fixed_small")
    np.testing.assert_array_equal(sched.timesteps.numpy(),SCHEDULE)
    if sched.variance_type!="fixed_small" or sched.config.variance_type!="fixed_small":
        raise ValueError("Unexpected sampling variance")
    return net.eval().to("mps"),sched


@torch.inference_mode()
def finish(net, sched, vec, dose, states, seeds):
    n=len(seeds)
    idx=batch_indices(n)
    gen=streams(seeds[idx])
    x=torch.from_numpy(states[idx].copy())
    edit=Edit(vec,dose)
    handle=net.up_blocks[1].register_forward_hook(edit)
    trace=[]
    try:
        for t in SUFFIX:
            edit.time=t
            x=step(net,sched,x,t,gen,"mps",torch.float16)
            trace.append(rng_hash(gen[:n]))
    finally:
        handle.remove()
    if edit.coverage!={t:len(idx) for t in WINDOW}:
        raise ValueError("Window/condition coverage mismatch")
    images=x[:n].numpy()
    if not np.isfinite(images).all() or np.max(np.abs(images))>1.00001:
        raise ValueError("Invalid endpoint values")
    return images,trace


def run_batch(name, net, sched, vec):
    r=load_roots(name)
    recorded=sources_of(r)
    doses=DOSES[name]
    base,trace=finish(net,sched,vec,0.,r.states,r.suffix)
    np.testing.assert_array_equal(base,r.neutral)
    if trace!=r.trace:
        raise ValueError("Archived baseline RNG did not replay")
    print(f"{name} all {len(r.ids)} zero-dose endpoints and innovation traces replayed",flush=True)
    images=[]
    for dose in doses:
        signed=[]
        for sign in SIGNS:
            x,new_trace=finish(net,sched,vec,sign*dose,r.states,r.suffix)
            if new_trace!=trace:
                raise ValueError("Edited suffix RNG mismatch")
            signed.append(x)
        images.append(signed)
        print(f"{name} finished +- {dose}",flush=True)
    archive,metadata=paths(name)
    if recorded!=sources_of(r):
        raise ValueError("An input changed during generation")
    part=archive.with_suffix(".npz.part")
    with part.open("wb") as f:
        np.savez_compressed(f,images=np.asarray(images),baseline=base,root_ids=r.ids,origin_seeds=r.origins,
                            suffix_seeds=r.suffix, doses=doses,signs=SIGNS,window=WINDOW)
    part.replace(archive)
    meta=dict(batch=name,sources=recorded,output_sha256=digest(archive),weight_sha256=WEIGHTS,
              direction_norm=float(np.linalg.norm(vec.astype(np.float64))),window=list(WINDOW),
              suffix_grid=list(SUFFIX),innovation_trace=trace,variance_type="fixed_small",steps=50,
              roots=len(r.ids),n_edited=len(r.ids)*2*len(doses),n_zero=len(r.ids),
              torch=str(torch.__version__),diffusers=diffusers.__version__,device="mps",dtype="float16",
              zero_matches_archived_neutral=True,rng_matches_archived_all_conditions=True)
    metadata.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n")


def verify_batch(name):
    archive,metadata=paths(name)
    r=load_roots(name)
    info=read_json(metadata)
    if info["sources"]!=sources_of(r) or digest(archive)!=info["output_sha256"]:
        raise ValueError(f"{name} archive/input fingerprint mismatch")
    if info["innovation_trace"]!=r.trace or info["weight_sha256"]!=WEIGHTS:
        raise ValueError("Incorrect source trace or weight")
    with np.load(archive) as a:
        for k,expected in (("root_ids",r.ids),("origin_seeds",r.origins),("suffix_seeds",r.suffix),
                           ("baseline",r.neutral),("doses",DOSES[name]),("window",WINDOW),("signs",SIGNS)):
            np.testing.assert_array_equal(a[k],expected)
        images=a["images"]
        if images.shape!=(len(DOSES[name]),2,len(r.ids),3,32,32) or images.dtype!=np.float32:
            raise ValueError("Wrong edited archive layout")
        if not np.isfinite(images).all() or np.max(np.abs(images))>1.00001:
            raise ValueError("Invalid archive pixels")
    return r


@torch.inference_mode()
def replay_batch(name, net, sched, vec):
    r=verify_batch(name)
    # Independent prefix from original seeds, without reading the stored t=480 input for generation.
    gs=streams(r.origins[:32])
    state=torch.stack([torch.randn((3,32,32),generator=g) for g in gs])
    for t in (t for t in SCHEDULE if t>480):
        state=step(net,sched,state,t,gs,"mps",torch.float16)
    np.testing.assert_array_equal(state.numpy(),r.states[:32])
    with np.load(paths(name)[0]) as a:
        im=a["images"][list(DOSES[name]).index(1.)]
        for dose,expected in ((0.,a["baseline"][:32]),(-1.,im[0,:32]),(1.,im[1,:32])):
            result,_=finish(net,sched,vec,dose,state.numpy(),r.suffix[:32])
            np.testing.assert_array_equal(result,expected)
    print(f"{name}: exact replay of 32 prefixes and 96 endpoints (zero, minus 1, plus 1)",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_mutually_exclusive_group(required=True)
    for option in ("run","verify","replay"):
        command.add_argument("--"+option,dest="mode",action="store_const",const=option)
    parser.add_argument("--batch",choices=(*BATCHES,"all"),default="all")
    args=parser.parse_args()
    read_json(HERE/"protocol.json")
    vec=get_vec()
    if args.mode!="verify":
        net,sched=model_inputs()
    for name in (BATCHES if args.batch=="all" else (args.batch,)):
        if args.mode=="run":
            run_batch(name,net,sched,vec)
        elif args.mode=="replay":
            replay_batch(name,net,sched,vec)
        else:
            verify_batch(name)
            print(f"{name}: inputs, cohort, doses, origins, suffixes, shared trace, zero and archive verified")


if __name__=="__main__":
    main()
