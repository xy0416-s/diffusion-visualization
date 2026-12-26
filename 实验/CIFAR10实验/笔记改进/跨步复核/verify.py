"""Validate published scores, cohort identities, cat selections and all summary tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from analyze import BASE, HERE, METHODS, SEEDS, SETS, statistics, write_csv
from extract import images_and_ids


def fingerprints(folder):
    inputs = [HERE / f for f in ("方案.md", "extract.py", "analyze.py", "figures.py", "verify.py")]
    inputs += [BASE / f for f in ("features.py", "requirements.lock.txt",
        "data/cifar-10-binary.tar.gz", "data/config.json", "data/scheduler_config.json",
        "data/diffusion_pytorch_model.safetensors", "results/split.npz",
        "results/ddpm_0.npz", "results/ddpm_100.npz", "跨时间步分析/cross_predictions.npz")]
    outputs = [folder / n for n in ("scores.npz", "regression.json", "extraction.json",
        "metrics.csv", "paired.csv", "class_changes.csv", "cat_examples.csv", "cat_examples.png",
        "holdout_margin.png", *(f"up_0_{seed}.npz" for seed in SEEDS))]
    def digest(paths, base):
        hashes = {}
        for p in paths:
            with p.open("rb") as f:
                hashes[str(p.relative_to(base))] = hashlib.file_digest(f,"sha256").hexdigest()
        return hashes
    return {"project_inputs": digest(inputs, BASE), "outputs": digest(outputs, folder)}


def validate(folder, seal=False):
    _, y, ids = images_and_ids()
    reg = json.loads((folder / "regression.json").read_text())
    with (np.load(folder / "scores.npz") as scores,
          np.load(BASE / "跨时间步分析/cross_predictions.npz") as original):
        np.testing.assert_array_equal(scores["ids"].ravel(), ids[5000:])
        np.testing.assert_array_equal(scores["y"].ravel(), y[5000:])
        np.testing.assert_array_equal(scores["cohorts"], SETS)
        np.testing.assert_array_equal(scores["methods"], METHODS)
        np.testing.assert_array_equal(scores["seed"], SEEDS)
        p = scores["scores"].argmax(-1)
        for m, key in enumerate(("up_100_0","up_0_centered","up_0_0")):
            agreement = (p[0,m,0] == original[key]).mean()
            np.testing.assert_equal(agreement, reg[key+"_fresh_feature_prediction_agreement"])
            np.testing.assert_equal(reg[key+"_from_archive"], True)
            if reg["max_abs_feature_error_seed43"] == 0:
                np.testing.assert_array_equal(p[0,m,0], original[key])
        old_truth = scores["y"][0]
        cat = old_truth == 3
        old_ids = scores["ids"][0]
        flip = (p[0,0,0]==3)&(p[0,1,0]!=3)
        kept = (p[0,0,0]==3)&(p[0,1,0]==3)
        expect = np.r_[np.sort(old_ids[cat&flip])[:8], np.sort(old_ids[cat&kept])[:8]]
    with (folder / "cat_examples.csv").open() as f:
        np.testing.assert_array_equal([int(row["official_id"]) for row in csv.DictReader(f)],expect)
    with tempfile.TemporaryDirectory() as temp:
        for name, rows in statistics(folder / "scores.npz").items():
            path = Path(temp) / name
            write_csv(path, rows)
            if path.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"Summary differs: {name}")
    actual = fingerprints(folder)
    manifest = folder / "sha256.json"
    if seal:
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(actual, f, ensure_ascii=False, indent=2)
            f.write("\n")
    if actual != json.loads(manifest.read_text()):
        raise ValueError("Input or output differs from the published fingerprints")
    print("Verified original and held-out IDs, original predictions, cat examples, 3 tables, and hashes.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir",type=Path,default=HERE)
    cli.add_argument("--seal", action="store_true", help="Write the initial manifest in a new run directory")
    args = cli.parse_args()
    validate(args.dir, args.seal)
