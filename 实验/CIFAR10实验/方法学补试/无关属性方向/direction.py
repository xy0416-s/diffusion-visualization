"""Fit the preregistered paired-brightness direction at CIFAR DDPM up[1], t=100."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from features import DATA, OUT, check, dataset

PROTO = HERE / "protocol.json"
ARCHIVE = HERE / "direction.npz"
META = HERE / "direction_meta.json"
WEIGHTS = "1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"
NTRAIN, NVAL, SEED, T, BATCH = 4000, 1000, 630610, 100, 32
MODEL_SHAPE = (256, 2, 2)
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bright_dark(x):
    if x.min() < -1 or x.max() > 1 or not torch.isfinite(x).all():
        raise ValueError("Expected finite input pixels in [-1,1]")
    common = x * .8
    return common + .2, common - .2


def matched_vector(train_diff, candidate):
    """Accept training differences only; no orthogonalization or sign selection."""
    raw = np.mean(train_diff, axis=0, dtype=np.float64)
    norm = np.linalg.norm(raw)
    target_norm = np.linalg.norm(np.asarray(candidate, dtype=np.float64))
    if not np.isfinite(norm+target_norm) or min(norm, target_norm) <= 0:
        raise ValueError("Invalid direction")
    unit = raw / norm
    return raw, unit, (unit * target_norm).astype("float32")


def ref_candidate():
    with np.load(BASE/"采样器复核/生成干预/outputs.npz") as old:
        if str(old["names"][0]) != "ship_minus_plane":
            raise ValueError("Expected the frozen target direction")
        candidate = old["vectors"][0]
    with np.load(OUT / "split.npz") as s, np.load(OUT / "ddpm_100.npz") as f:
        ids = s["ids"]
        np.testing.assert_array_equal(s["sizes"],[NTRAIN, NVAL, 2000])
        np.testing.assert_array_equal(f["ids"],ids)
        y = s["y"][:NTRAIN]
        h = f["up"][:NTRAIN].astype(np.float64)
        computed = (h[y==8].mean(0) - h[y==0].mean(0)).astype("float32").reshape(MODEL_SHAPE)
        np.testing.assert_array_equal(candidate, computed)
    return candidate


def statistics(arr):
    diffs, candidate = arr["paired_feature_delta"], arr["candidate"]
    raw, unit, vec = matched_vector(diffs[:NTRAIN], candidate)
    if diffs.shape != (NTRAIN+NVAL,*MODEL_SHAPE) or diffs.dtype != np.float32:
        raise ValueError("Invalid paired feature cache")
    for key,val in (("vec",vec),("unit",unit),("raw",raw)):
        np.testing.assert_array_equal(arr[key], val)
    flat = unit.reshape(-1)
    projection = np.einsum("ij,j->i", diffs[NTRAIN:].reshape(NVAL,-1), flat, dtype=np.float64)
    np.testing.assert_array_equal(projection, arr["val_projection_delta"])
    def summary(p):
        if not np.isfinite(p).all() or not len(p):
            raise ValueError("Invalid validation projections")
        return dict(n=len(p), n_positive=int((p>0).sum()), paired_positive_rate=float((p>0).mean()),
                    mean=float(p.mean()), median=float(np.median(p)), sd=float(p.std(ddof=1)),
                    range_2p5_97p5=np.quantile(p,[.025,.975]).tolist())
    np.testing.assert_array_equal(np.bincount(arr["labels"][:NTRAIN]), np.repeat(400,10))
    np.testing.assert_array_equal(np.bincount(arr["labels"][NTRAIN:]), np.repeat(100,10))
    if len(np.unique(arr["ids"])) != NTRAIN+NVAL:
        raise ValueError("Split IDs overlap")
    tnorm = float(np.linalg.norm(candidate.astype(np.float64)))
    vnorm = float(np.linalg.norm(vec.astype(np.float64)))
    np.testing.assert_allclose(vnorm, tnorm, rtol=1e-7)
    return dict(training_pairs=NTRAIN, validation_pairs=NVAL, raw_norm=float(np.linalg.norm(raw)),
                target_norm=tnorm, matched_norm=vnorm,
                cosine_target_brightness=float(flat @ candidate.astype(np.float64).reshape(-1)/tnorm),
                train_y_counts=np.bincount(arr["labels"][:NTRAIN]).tolist(),
                validation=summary(projection),
                validation_by_class={name: summary(projection[arr["labels"][NTRAIN:] == i])
                                     for i,name in enumerate(CLASS_NAMES)},
                clean_pair_rgb_delta_0_1=.2)


def sources():
    ps=[PROTO, DATA/"diffusion_pytorch_model.safetensors",DATA/"config.json",DATA/"scheduler_config.json",
        DATA/"cifar-10-binary.tar.gz", BASE/"采样器复核/生成干预/outputs.npz", OUT/"ddpm_100.npz", OUT/"split.npz",
        BASE/"features.py"]
    return {str(p.relative_to(BASE)):digest(p) for p in ps}


@torch.inference_mode()
def extract(require_mps):
    from diffusers import DDPMScheduler, UNet2DModel
    lock=digest(PROTO)
    torch.set_num_threads(2)
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",WEIGHTS)
    x, y, ids = dataset()
    n = NTRAIN+NVAL
    x,y,ids = x[:n],y[:n],ids[:n]
    with np.load(OUT/"split.npz") as s:
        np.testing.assert_array_equal(ids,s["ids"][:n])
        np.testing.assert_array_equal(y,s["y"][:n])
    dev="mps" if torch.backends.mps.is_available() else "cpu"
    if require_mps and dev != "mps":
        raise RuntimeError("MPS not accessible")
    dtype=torch.float16 if dev=="mps" else torch.float32
    net,info=UNet2DModel.from_pretrained(str(DATA),torch_dtype=dtype,use_safetensors=True,
                                         local_files_only=True,output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    net.eval().to(dev)
    sched=DDPMScheduler.from_pretrained(str(DATA), local_files_only=True)
    eps=torch.randn(x.shape, generator=torch.Generator(device="cpu").manual_seed(SEED))
    t=torch.tensor([T],dtype=torch.long)
    activation=[]
    def hook(_module,_inputs,out):
        if out.shape[1:]!=(256,16,16):
            raise ValueError("Unexpected hook shape")
        activation.append(adaptive_avg_pool2d(out.float(),2).cpu().numpy())
    handle=net.up_blocks[1].register_forward_hook(hook)
    deltas=np.empty((n,*MODEL_SHAPE),dtype=np.float32)
    try:
        for i in range(0,n,BATCH):
            hi,lo=bright_dark(x[i:i+BATCH])
            for view in (hi,lo):
                xt=sched.add_noise(view,eps[i:i+BATCH],t)
                net(xt.to(dev,dtype=dtype),T)
            if len(activation)!=2:
                raise ValueError("Expected both paired features")
            deltas[i:i+BATCH] = activation[0]-activation[1]
            activation.clear()
            if i%1024==0:
                print(f"paired brightness {dev} {i+len(hi)}/{n}", flush=True)
    finally:
        handle.remove()
    if digest(PROTO)!=lock:
        raise ValueError("Changed protocol")
    candidate=ref_candidate()
    raw,unit,vec=matched_vector(deltas[:NTRAIN], candidate)
    proj=np.einsum("ij,j->i", deltas[NTRAIN:].reshape(NVAL,-1),unit.reshape(-1),dtype=np.float64)
    return dict(vec=vec, candidate=candidate, raw=raw, unit=unit, paired_feature_delta=deltas, ids=ids,
                labels=y, val_projection_delta=proj), dict(device=dev,dtype=str(dtype),torch=str(torch.__version__),
                numpy=np.__version__, alpha_bar=float(sched.alphas_cumprod[T]),noise_seed=SEED,
                training_and_validation_order="first 4000 archived train, next 1000 archived val; test excluded",
                function="0.8*x+0.2 minus 0.8*x-0.2, identical epsilon per image index, pooled up_blocks[1]",
                batch=BATCH, protocol_sha256=lock)


def verify():
    meta=json.loads(META.read_text())
    if digest(ARCHIVE)!=meta["archive_sha256"] or sources()!=meta["sources"]:
        raise ValueError("Direction inputs or cached outputs changed")
    with np.load(ARCHIVE) as a:
        np.testing.assert_array_equal(a["candidate"],ref_candidate())
        with np.load(OUT/"split.npz") as s:
            for k,src in (("ids","ids"),("labels","y")):
                np.testing.assert_array_equal(a[k],s[src][:NTRAIN+NVAL])
        if statistics(a)!=meta["metrics"]:
            raise ValueError("Recomputed direction statistics differ")
    print("Verified training-only fit, matched norm, stored per-pair deltas and 1000 held-out projections.",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--replay",action="store_true",help="Re-extract every paired activation and compare exactly")
    cli.add_argument("--require-mps",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify()
        return
    if args.replay:
        verify()
    arr,meta=extract(args.require_mps)
    if args.replay:
        with np.load(ARCHIVE) as cached:
            for k,v in arr.items():
                np.testing.assert_array_equal(v,cached[k])
        print("Exact full paired activation replay passed.")
        return
    metrics=statistics(arr)
    part=ARCHIVE.with_suffix(".part")
    with part.open("wb") as f:
        np.savez_compressed(f,**arr)
    part.replace(ARCHIVE)
    meta.update(archive_sha256=digest(ARCHIVE),script_sha256=digest(Path(__file__)),sources=sources(),metrics=metrics)
    META.write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("Direction saved",metrics["validation"],"cosine",metrics["cosine_target_brightness"],flush=True)


if __name__=="__main__":
    main()
