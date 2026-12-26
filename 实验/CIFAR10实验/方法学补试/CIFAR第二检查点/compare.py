"""Model comparison on an archived, paired CIFAR-10 input. Run with --run, --verify, or --replay."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from evaluate import mlp_probe, predict
from features import DATA, OUT, check
P = json.loads((HERE / "protocol.json").read_text())
MODEL = HERE / "model"
N, V, M = 4000, 1000, 2000
BEGIN = N + V


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def contents():
    with np.load(OUT / "split.npz") as s, np.load(OUT / "ddpm_100.npz") as d:
        ids, y = s["ids"], s["y"]
        np.testing.assert_array_equal(s["sizes"], [N, V, M])
        np.testing.assert_array_equal(ids, d["ids"])
        assert len(np.unique(ids)) == len(ids) == BEGIN + M
        assert (ids[:BEGIN] < 50000).all() and (ids[BEGIN:] >= 50000).all()
        return ids, y, d["pixels"].reshape(-1, 3, 32, 32)


def net_and_device():
    check(MODEL/"second.bin", "sha256", P["weight_sha256"])
    config = UNet2DModel.load_config(MODEL)
    model = UNet2DModel.from_config(config)
    # Diffusers changed legacy Attention parameter names; no third-party code is loaded.
    sd = torch.load(MODEL/"second.bin", map_location="cpu", weights_only=True)
    expected = model.state_dict()
    translated = {}
    rename = {".query.": ".to_q.", ".key.": ".to_k.", ".value.": ".to_v.", ".proj_attn.": ".to_out.0."}
    for name, tensor in sd.items():
        if name not in expected:
            for a, b in rename.items():
                name = name.replace(a, b)
        if name in translated:
            raise ValueError(f"Duplicate translated key {name}")
        translated[name] = tensor
    model.load_state_dict(translated, strict=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    return model.eval().to(device=dev, dtype=dtype), dev, dtype


@torch.inference_mode()
def extract(x):
    sched = DDPMScheduler.from_config(DDPMScheduler.load_config(MODEL))
    ref = DDPMScheduler.from_config(DDPMScheduler.load_config(DATA))
    torch.testing.assert_close(sched.alphas_cumprod, ref.alphas_cumprod, atol=0, rtol=0)
    net, dev, dtype = net_and_device()
    activations = []
    def capture(mod, args, result):
        if result.shape[-2:] != (16, 16):
            raise ValueError(f"Unmatched output resolution: {result.shape}")
        activations.append(torch.nn.functional.adaptive_avg_pool2d(result.float(), 2).flatten(1).cpu().numpy())
    handle = net.up_blocks[3].register_forward_hook(capture)
    try:
        for i in range(0, len(x), P["bs"]):
            net(torch.from_numpy(x[i:i+P["bs"]]).to(dev, dtype=dtype), P["t"])
            if i % 1024 == 0:
                print(dev, i, "/", len(x), flush=True)
    finally:
        handle.remove()
    z = np.concatenate(activations)
    assert z.shape[0] == len(x) and np.isfinite(z).all()
    return z, dict(device=dev, dtype=str(dtype), block=3, hw=16, raw_dim=z.shape[1],
                   alpha_bar=float(sched.alphas_cumprod[P["t"]]), weights=P["weight_sha256"],
                   torch=str(torch.__version__))


def paired_ci(diff, y):
    rng = np.random.default_rng(P["boot_seed"])
    sums = np.zeros(P["boot"])
    for c in range(10):
        v = diff[y == c]
        if len(v) != M // 10:
            raise ValueError("Unexpected test stratum size")
        sums += v[rng.integers(len(v), size=(len(sums), len(v)))].sum(1)
    return [float(diff.mean()), *np.quantile(sums/M, [.025,.975]).tolist()]


def evaluate(z, ids, y):
    pca = PCA(64, svd_solver="randomized", random_state=P["seed"]).fit(z[:N])
    projected = pca.transform(z)
    z = np.ascontiguousarray(StandardScaler().fit(projected[:N]).transform(projected), dtype=np.float32)
    net, epoch = mlp_probe(z[:BEGIN], y[:BEGIN])
    lr = LogisticRegression(C=.1, max_iter=500).fit(z[:N], y[:N])
    nprobs = {"second_mlp": predict(net, z[BEGIN:]), "second_linear": lr.predict(z[BEGIN:])}
    with np.load(OUT/"predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids[BEGIN:])
        np.testing.assert_array_equal(f["y"], y[BEGIN:])
        for name, k in (("reference","up_100"), ("pixels","pixels_100")):
            nprobs[name+"_mlp"] = f[k]
            nprobs[name+"_linear"] = f[k+"_linear"]
    truth = y[BEGIN:]
    scores = {k:(a == truth).astype(np.int8) for k,a in nprobs.items()}
    ratios = {k:float(a.mean()) for k,a in scores.items()}
    delta = {f"{a}_minus_{b}_{p}":paired_ci(scores[a+"_"+p]-scores[b+"_"+p],truth)
             for p in ("mlp","linear") for a,b in (("second","pixels"),("reference","pixels"),("second","reference"))}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["image_id","true_class",*nprobs.keys()])
    writer.writerows(zip(ids[BEGIN:], truth, *nprobs.values()))
    return dict(n_test=M,best_validation_epoch=epoch,accuracy=ratios,
                contrast_estimate_and_95pct_image_bootstrap=delta,
                retained_variance=float(pca.explained_variance_ratio_.sum())), buf.getvalue()


def main(mode):
    torch.set_num_threads(1)
    ids, y, x = contents()
    protocol_sha=filehash(HERE/"protocol.json")
    inputs = {str(p.relative_to(BASE)):filehash(p) for p in
              (OUT/"split.npz",OUT/"ddpm_100.npz",OUT/"predictions.npz",MODEL/"config.json",
               MODEL/"scheduler_config.json",DATA/"scheduler_config.json")}
    check(DATA/"diffusion_pytorch_model.safetensors","sha256",P["reference_weight_sha256"])
    check(MODEL/"second.bin","sha256",P["weight_sha256"])
    feat = HERE/"features.npz"
    if mode == "run":
        z, runtime = extract(x)
        np.savez_compressed(feat,features=z,ids=ids)
        (HERE/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    else:
        with np.load(feat) as f:
            np.testing.assert_array_equal(f["ids"],ids)
            z=f["features"]
        if mode == "replay":
            fresh, rt=extract(x)
            saved_rt=json.loads((HERE/"runtime.json").read_text())
            if (saved_rt["device"],saved_rt["dtype"]) != (rt["device"],rt["dtype"]):
                raise RuntimeError("Exact full replay requires the archived device/precision")
            np.testing.assert_array_equal(fresh,z)
    metrics, rows=evaluate(z,ids,y)
    metrics.update(protocol_sha256=protocol_sha,source_sha256=inputs,feature_file_sha256=filehash(feat))
    if mode != "run":
        if metrics != json.loads((HERE/"metrics.json").read_text()) or rows!=(HERE/"per_image.csv").read_text():
            raise ValueError("Recomputed metrics or paired predictions differ")
    else:
        (HERE/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
        (HERE/"per_image.csv").write_text(rows)
    print(mode,metrics["accuracy"],metrics["contrast_estimate_and_95pct_image_bootstrap"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    for m in ("run","verify","replay"):
        flags.add_argument("--"+m,dest="mode",action="store_const",const=m)
    with threadpool_limits(limits=2,user_api="blas"):
        main(parser.parse_args().mode)
