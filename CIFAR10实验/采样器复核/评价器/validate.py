"""Evaluate the frozen scorer on all official CIFAR-10 test images; check original subset too."""
import argparse
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

from score import HERE, MEAN, STD, SHA256, predict_proba

BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from features import DATA, OUT, check

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def test_set():
    source = DATA / "cifar-10-binary.tar.gz"
    check(source, "md5", "c32a1d4ab5d03f1284b67883e8d87530")
    with tarfile.open(source) as tf:
        path, = [m for m in tf if m.isfile() and Path(m.name).name == "test_batch.bin"]
        records = np.frombuffer(tf.extractfile(path).read(), dtype=np.uint8).reshape(10000, 3073)
    return (records[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)/127.5 - 1,
            records[:, 0].astype(np.int64))


def summarize(pred, y, subset):
    labels = pred.argmax(1)
    groups = {}
    for name, idx in (("official", np.arange(len(y))), ("project", subset)):
        truth, guess = y[idx], labels[idx]
        groups[name] = dict(n=len(idx), correct=int((truth == guess).sum()), accuracy=float((truth == guess).mean()),
                            recall={key:float((guess[truth == c] == c).mean()) for c,key in enumerate(CLASSES)})
    return dict(weights_sha256=SHA256, image_mean=MEAN, image_std=STD, evaluator="cifar10_resnet56",
                order=CLASSES, groups=groups)


def main(verify):
    torch.set_num_threads(2)
    images, y = test_set()
    with np.load(OUT / "split.npz") as split:
        subset = split["ids"][-2000:] - 50000
        assert len(np.unique(subset)) == 2000 and np.all((subset >= 0) & (subset < len(y)))
        np.testing.assert_array_equal(y[subset], split["y"][-2000:])
    pred = predict_proba(images)
    text = json.dumps(summarize(pred, y, subset), indent=2, ensure_ascii=False) + "\n"
    path = HERE / "real_predictions.npz"
    if verify:
        with np.load(path) as data:
            np.testing.assert_array_equal(data["ids"], 50000 + np.arange(len(y)))
            np.testing.assert_array_equal(data["labels"], y)
            np.testing.assert_array_equal(data["project_rows"], subset)
            np.testing.assert_allclose(data["probabilities"], pred, atol=2e-6, rtol=1e-5)
        if text != (HERE / "validation.json").read_text():
            raise ValueError("Real-data classification metrics changed")
    else:
        np.savez_compressed(path, ids=50000 + np.arange(len(y)), labels=y, project_rows=subset, probabilities=pred)
        (HERE / "validation.json").write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args().verify)
