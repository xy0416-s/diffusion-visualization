"""Post-hoc paired texture sensitivity check on the fixed 64 roots and real controls."""
import argparse
import csv
import io
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import convolve1d
import torch

from score import HERE, predict_proba
from validate import test_set

BASE = HERE.parents[1]
OLD = BASE / "笔记改进" / "反向分叉"
sys.path.insert(0, str(OLD))
from evaluator import ImageCNN


def lowpass(x):
    # Separable 3x3 binomial kernel. Never blur across color channels or examples.
    kernel = [0.25, 0.5, 0.25]
    return convolve1d(convolve1d(x, kernel, axis=2, mode="reflect"), kernel, axis=3, mode="reflect")


def analyze():
    torch.set_num_threads(2)
    model = ImageCNN()
    model.load_state_dict(torch.load(OLD / "cnn.pt", weights_only=True, map_location="cpu"))
    model.eval()
    @torch.inference_mode()
    def old_prob(images):
        return torch.cat([model(b).softmax(1) for b in torch.from_numpy(images).split(64)]).numpy()

    datasets = {}
    for key in ("large50", "small50"):
        with np.load(HERE.parent / "分叉与采样" / (key+".npz")) as f:
            np.testing.assert_array_equal(f["roots"], np.arange(64))
            datasets[key] = f["final"]
    x, _ = test_set()
    with np.load(BASE / "results/split.npz") as data:
        datasets["real_2000"] = x[data["ids"][-2000:] - 50000]
    rows = []
    for key, x in datasets.items():
        blurred = lowpass(x)
        for name, classify in (("old_CNN", old_prob), ("ResNet56", predict_proba)):
            before, after = classify(x), classify(blurred)
            label_before, label_after = before.argmax(1), after.argmax(1)
            rows.append(dict(group=key, evaluator=name, n=len(x), before_frog=int((label_before==6).sum()),
                             after_frog=int((label_after==6).sum()),
                             before_mean_pfrog=float(before[:,6].mean()), after_mean_pfrog=float(after[:,6].mean()),
                             total_top1_flips=int((label_before!=label_after).sum())))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    verify = cli.parse_args().verify
    path = HERE / "texture_check.csv"
    result = analyze()
    if verify:
        if result != path.read_text():
            raise ValueError("Texture sensitivity results changed")
    else:
        path.write_text(result)
    print(result)
