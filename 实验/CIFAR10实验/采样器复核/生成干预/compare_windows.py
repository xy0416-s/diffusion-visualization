"""Quantify paired contrasts for the secondary late window and the early-minus-late difference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from analyze import EVALUATORS, METRICS, evaluate, gap, ci, csv_bytes
from intervene import HERE, BRANCH, NROOTS, NAMES, digest
from late_window import LATE


def run(folder, verify):
    torch.set_num_threads(3)
    late_meta=json.loads((folder/"late_sampling.json").read_text())
    early_meta=json.loads((folder/"sampling.json").read_text())
    if (late_meta["noise_digests"] != early_meta["noise_digests"][-8:]
            or late_meta["variance_type"]!="fixed_small" or late_meta["output_sha256"]!=digest(folder/"late_outputs.npz")
            or late_meta["roots_sha256"]!=digest(BRANCH/"roots_t480.npz")):
        raise ValueError("Late window has different root, sampler or later RNG draws")
    with np.load(folder/"late_outputs.npz") as l, np.load(folder/"outputs.npz") as e:
        np.testing.assert_array_equal(l["baseline"],e["baseline"])
        np.testing.assert_array_equal(l["zero"],e["zero"])
        np.testing.assert_array_equal(l["window"],LATE)
        np.testing.assert_array_equal(l["roots"],e["roots"])
        ims=l["images"]
        assert ims.shape==(4,2,NROOTS,3,32,32)
        pixel=np.sqrt(np.mean((ims[0,1].astype(float)-ims[0,0])**2,axis=(1,2,3)))
    ev=evaluate(ims.reshape(-1,3,32,32))
    draws=np.random.default_rng(42).integers(0,NROOTS,(5000,NROOTS))
    rows=[]
    archive={}
    with np.load(folder/"scores.npz") as saved:
        for label,p in zip(EVALUATORS,ev,strict=True):
            probs=p.reshape(4,2,NROOTS,10)
            archive[label]=probs
            for metric in METRICS:
                if label=="HOG_SVM" and metric=="log_odds":
                    continue
                late=gap(probs,metric)
                early=gap(saved[label][:,1],metric)
                d_early=early[:,1]-early[:,0]
                d_late=late[:,1]-late[:,0]
                for mode,delta in (("late",d_late),("early_minus_late",d_early-d_late)):
                    for comparison,stat in zip((*NAMES,"candidate_minus_mean_random"),
                                                (*delta,delta[0]-delta[1:].mean(0)), strict=True):
                        rows.append(dict(window=mode,evaluator=label,metric=metric,comparison=comparison,**ci(stat,draws)))
    output=csv_bytes(rows)
    diagnostic=dict(n_roots=NROOTS, baseline_bit_equal=True, last_eight_rng_states_bit_equal=True,
                    late_candidate_pixel_rms=ci(pixel,draws))
    ident=(json.dumps(diagnostic,indent=2)+"\n").encode()
    if verify:
        assert (folder/"windows.csv").read_bytes()==output
        assert (folder/"windows.json").read_bytes()==ident
        with np.load(folder/"late_scores.npz") as saved:
            for k,x in archive.items():
                np.testing.assert_array_equal(saved[k],x)
    else:
        (folder/"windows.csv").write_bytes(output)
        (folder/"windows.json").write_bytes(ident)
        np.savez_compressed(folder/"late_scores.npz",**archive)
    print([r for r in rows if r["evaluator"]=="ResNet" and r["metric"]=="ship_minus_plane"
           and r["comparison"]=="candidate_minus_mean_random"], diagnostic,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    run(a.out,a.verify)
