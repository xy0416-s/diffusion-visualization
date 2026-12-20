"""Read-only chance comparisons for input occlusion, conditional on each image's drops."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent


def count_test(chosen, eligible):
    """Under independent uniform choices, each image's success probability is its eligible fraction."""
    n, k = eligible.shape
    p = eligible.mean(axis=1)
    observed = int(eligible[np.arange(n), chosen].sum())
    mass = np.ones(1)
    for prob in p:
        mass = np.convolve(mass, [1 - prob, prob])
    upper = float(mass[observed:].sum())
    lower = float(mass[:observed+1].sum())
    return dict(observed=observed, expected=float(p.sum()), rate_null=float(p.mean()),
                n_images=n, n_tiles=k, null_upper=upper, null_two_tail=min(1., 2*min(upper, lower)))


def summarize(drops, response):
    if drops.ndim != 2 or response.shape != drops.shape or not np.isfinite(drops).all() or not np.isfinite(response).all():
        raise ValueError("Expected aligned finite image-by-tile arrays")
    peak = response.argmax(1)
    maxima = drops == drops.max(axis=1, keepdims=True)
    positive = drops > drops.mean(axis=1, keepdims=True)
    delta = drops[np.arange(len(peak)), peak] - drops.mean(1)
    nonzero = int((delta != 0).sum())
    return dict(maximum=count_test(peak, maxima), above_row_mean=count_test(peak, positive),
                images_with_tied_maximum=int((maxima.sum(1) > 1).sum()),
                images_with_tied_response_peak=int(((response == response.max(1, keepdims=True)).sum(1) > 1).sum()),
                neutral=int((delta == 0).sum()), positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                sign_test_p50=float(binomtest(int((delta > 0).sum()), nonzero, .5).pvalue) if nonzero else 1.,
                mean=float(delta.mean()), median=float(np.median(delta)),
                q025_q25_q75_q975=np.quantile(delta, [.025, .25, .75, .975]).tolist())


def from_archive(folder):
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        y, rivals = f["y"], f["rivals"]
        idx = np.arange(len(y))
        original, masked = f["original"], f["masked"]
        drops = ((original[idx, y] - original[idx, rivals])[:, None]
                 - (masked[idx, :, y] - masked[idx, :, rivals]))
        return summarize(drops, f["tile_contributions"])


def run(folder, verify):
    result = from_archive(folder)
    path = folder / "chance.json"
    if verify:
        stored = json.loads(path.read_text())
        # Compare numerical values, independent of JSON formatting and runtime repr.
        def compare(left, right):
            if isinstance(left, dict):
                if left.keys() != right.keys():
                    raise ValueError("Unexpected keys in chance.json")
                for k in left:
                    compare(left[k], right[k])
            else:
                np.testing.assert_allclose(left, right, atol=1e-14, rtol=1e-10)
        compare(result, stored)
        print("Verified chance baselines, paired sign test and empirical quantiles.")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.out, args.verify)
