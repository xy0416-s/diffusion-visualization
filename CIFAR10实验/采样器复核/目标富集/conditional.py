"""Independent root pool, selected by old-CNN neutral scores before editing."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import UNet2DModel

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent / "生成干预", HERE.parent / "分叉与采样", HERE.parent / "评价器"):
    sys.path.insert(0, str(folder))
from intervene import DATA, OLD_B, WEIGHTS, WINDOW, Edit, check, digest, step, streams, train_directions
from sampling import rng_hash, scheduler
from score import SHA256 as SCORER_HASH, predict_proba
from evaluator import ImageCNN, descriptor, load_evaluators

POOL = 256
N = 32
ORIGIN = 1861000
SUFFIX = 1961000


def select(prob):
    pref = prob[:, 8] > prob[:, 0]
    groups = []
    for c in (0, 8):
        idx = np.flatnonzero(pref == (c == 8))
        if len(idx) < N:
            raise ValueError("Insufficient preregistered stratum size")
        groups.append(idx[np.argsort(-prob[idx, c], kind="stable")[:N]])
    return np.concatenate(groups)


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
    model, info = UNet2DModel.from_pretrained(str(DATA), torch_dtype=dtype, use_safetensors=True,
                                               local_files_only=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(info)
    model.eval().to(dev)
    sched = scheduler(50, "fixed_small")
    ts = sched.timesteps.tolist()
    i480 = ts.index(480)
    roots = np.arange(POOL)
    gs = streams(ORIGIN + roots)
    state = torch.stack([torch.randn((3,32,32), generator=g) for g in gs])
    for t in ts[:i480]:
        state = step(model, sched, state, t, gs, dev, dtype)

    def finish(idx, edit=None):
        x = state[idx].clone()
        gens = streams(SUFFIX + idx)
        trace = []
        hook = model.up_blocks[1].register_forward_hook(edit) if edit is not None else None
        try:
            for t in ts[i480:]:
                if edit is not None:
                    edit.time = t
                x = step(model, sched, x, t, gens, dev, dtype)
                trace.append(rng_hash(gens))
        finally:
            if hook is not None:
                hook.remove()
        if edit is not None and edit.coverage != {t:len(idx) for t in WINDOW}:
            raise ValueError("Incorrect edited timesteps")
        if not torch.isfinite(x).all() or x.abs().max() > 1.00001:
            raise ValueError("Invalid terminal image")
        return x.numpy(), trace

    neutral, _ = finish(roots)
    old = ImageCNN()
    old.load_state_dict(torch.load(OLD_B/"cnn.pt", weights_only=True, map_location="cpu"))
    old.eval()
    old_probs = torch.cat([old(b).softmax(1) for b in torch.from_numpy(neutral).split(64)]).numpy()
    idx = select(old_probs)
    print("Screened neutral trajectories, locked", len(idx), "roots", flush=True)
    vecs, _ = train_directions()
    base, reference = finish(idx)
    zero, trace = finish(idx, Edit(vecs[0],0))
    np.testing.assert_array_equal(neutral[idx], base)
    np.testing.assert_array_equal(base, zero)
    if trace != reference:
        raise ValueError("Zero replay noise mismatch")
    images = []
    for vec in vecs:
        endpoints = []
        for sign in (-1,1):
            img, trace = finish(idx, Edit(vec,sign))
            if trace != reference:
                raise ValueError("Shared suffix noise mismatch")
            endpoints.append(img)
        images.append(endpoints)
    np.savez_compressed(out/"results.npz", root_ids=roots, selected=idx, root_seeds=ORIGIN + roots,
                        suffix_seeds=SUFFIX + roots, states=state[idx].numpy(), neutral=neutral, zero=zero,
                        selection_prob=old_probs, images=np.array(images), window=WINDOW)
    provenance = dict(device=dev, dtype=str(dtype), weight=WEIGHTS, scoring_weights=SCORER_HASH,
                      old_cnn_weights=digest(OLD_B/"cnn.pt"), variance_type="fixed_small", times=ts,
                      protocol=digest(HERE/"方案.md"), archive_sha256=digest(out/"results.npz"), common_trace=reference)
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    summarize(out, False)


def summarize(out, verify):
    torch.set_num_threads(2)
    with np.load(out/"results.npz") as f:
        roots = f["root_ids"]
        np.testing.assert_array_equal(roots, np.arange(POOL))
        np.testing.assert_array_equal(f["root_seeds"], ORIGIN+roots)
        np.testing.assert_array_equal(f["suffix_seeds"], SUFFIX+roots)
        np.testing.assert_array_equal(f["window"], WINDOW)
        old = ImageCNN()
        old.load_state_dict(torch.load(OLD_B/"cnn.pt", weights_only=True, map_location="cpu"))
        old.eval()
        with torch.inference_mode():
            selection_probs = torch.cat([old(b).softmax(1) for b in torch.from_numpy(f["neutral"]).split(64)]).numpy()
        np.testing.assert_allclose(f["selection_prob"], selection_probs, atol=1e-6)
        idx = select(selection_probs)
        np.testing.assert_array_equal(idx, f["selected"])
        np.testing.assert_array_equal(f["neutral"][idx], f["zero"])
        screening = predict_proba(f["neutral"])
        endpoints = f["images"].reshape(-1,3,32,32)
        probs = predict_proba(endpoints).reshape(4,2,len(idx),10).astype(np.float64)
        _, svm = load_evaluators()
        svm_decisions = svm.decision_function(descriptor(endpoints)).reshape(4,2,len(idx),10)
    margin = probs[...,8]-probs[...,0]
    diffs = margin[:,1]-margin[:,0]
    effect = diffs[0]-diffs[1:].mean(0)
    rng = np.random.default_rng(5401)
    draws = np.concatenate([rng.integers(0,N,(5000,N)), rng.integers(N,2*N,(5000,N))], axis=1)
    lo, hi = np.quantile(effect[draws].mean(1), [.025,.975])
    labels = probs.argmax(-1)
    a,b = labels[0]
    svm_delta = np.diff(svm_decisions[...,8]-svm_decisions[...,0],axis=1)[:,0]
    svm_effect = svm_delta[0] - svm_delta[1:].mean(0)
    def diag(p):
        labels = p.argmax(1)
        return dict(n=len(p), plane=int((labels==0).sum()), ship=int((labels==8).sum()),
                    median_plane=float(np.median(p[:,0])), median_ship=float(np.median(p[:,8])),
                    median_two_class_mass=float(np.median(p[:,0] + p[:,8])))
    summary = dict(pool=diag(screening), selected=diag(screening[idx]), by_screen_group=[
        diag(screening[part]) for part in np.split(idx,2)], candidate=float(diffs[0].mean()),
        random=differences_to_list(diffs[1:]), contrast=float(effect.mean()), ci95=[float(lo),float(hi)],
        stratum_effects_descriptive=[float(part.mean()) for part in np.split(effect,2)],
        random_transfers_minus_to_plus=[{"plane_to_ship":int(((m==0)&(p==8)).sum()),
                                         "ship_to_plane":int(((m==8)&(p==0)).sum())} for m,p in labels[1:]],
        exploratory_svm_decision_contrast=float(svm_effect.mean()),
        exploratory_svm_decision_ci95=np.quantile(svm_effect[draws].mean(1),[.025,.975]).tolist(),
        positive=int((effect>0).sum()), any_top1_change=int((a!=b).sum()), plane_to_ship=int(((a==0)&(b==8)).sum()),
        ship_to_plane=int(((a==8)&(b==0)).sum()), ship_net=int((b==8).sum()-(a==8).sum()),
        plane_net=int((b==0).sum()-(a==0).sum()))
    report = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    if verify:
        manifest=json.loads((out/"provenance.json").read_text())
        expected_meta = {"protocol": digest(HERE/"方案.md"), "weight": WEIGHTS,
                         "scoring_weights": SCORER_HASH, "old_cnn_weights": digest(OLD_B/"cnn.pt"),
                         "variance_type": "fixed_small", "times": list(range(980,-1,-20))}
        for key, value in expected_meta.items():
            if manifest.get(key) != value:
                raise ValueError(f"Conditional design or dependency mismatch: {key}")
        check(DATA/"diffusion_pytorch_model.safetensors", "sha256", WEIGHTS)
        gens = streams(SUFFIX + idx)
        trace = []
        for t in range(480,-1,-20):
            if t > 0:
                for g in gens:
                    torch.randn((1,3,32,32), generator=g)
            trace.append(rng_hash(gens))
        if trace != manifest["common_trace"]:
            raise ValueError("Final root RNG trace disagrees with independent replay")
        if digest(out/"results.npz") != manifest["archive_sha256"] or report != (out/"metrics.json").read_text():
            raise ValueError("Conditional audit mismatch")
    else:
        (out/"metrics.json").write_text(report)
    print(report)


def differences_to_list(x):
    return [float(row.mean()) for row in x]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    if args.verify:
        summarize(args.out, True)
    else:
        run(args.out)
