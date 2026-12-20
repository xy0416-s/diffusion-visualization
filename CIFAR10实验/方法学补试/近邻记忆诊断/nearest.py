"""Exhaustive, offline CIFAR RGB-neighbour and branch membership diagnostics."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
SRC = BASE / "采样器复核" / "分叉与采样"
DATA = BASE / "data"
P = json.loads((HERE / "protocol.json").read_text())


def digest(path, method="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, method).hexdigest()


def dataset():
    archive = DATA / "cifar-10-binary.tar.gz"
    if digest(archive, "md5") != P["archive_md5"]:
        raise ValueError("CIFAR archive mismatch")
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    with tarfile.open(archive, "r:gz") as handle:
        parts = [np.frombuffer(handle.extractfile(
            f"cifar-10-batches-bin/{name}.bin").read(), dtype=np.uint8
        ).reshape(10000, 3073) for name in names]
    tr = np.concatenate(parts[:5])
    return tr[:, 1:], tr[:, 0], parts[-1][:, 1:], parts[-1][:, 0]


def split(train, yt, test, ye):
    rng = np.random.default_rng(P["split_seed"])
    def unique(x, seen):
        out = []
        for i, im in enumerate(x):
            key = hashlib.sha256(im.tobytes()).digest()
            if key not in seen:
                seen.add(key)
                out.append(i)
        return np.array(out)
    seen = set()
    u, v = unique(train, seen), unique(test, seen)
    sizes = P["per_class"]
    out = {key: [] for key in sizes}
    for c in range(10):
        train_c = rng.permutation(u[yt[u] == c])
        test_c = rng.permutation(v[ye[v] == c])
        out["matched_train"].extend(train_c[:sizes["matched_train"]])
        offset = 0
        for key in ("test_gallery", "calibration", "audit"):
            size = sizes[key]
            out[key].extend(test_c[offset:offset + size])
            offset += size
    for key, value in out.items():
        if len(value) != 10 * sizes[key]:
            raise ValueError(f"Unexpected count for {key}")
    return {k: np.sort(v) for k, v in out.items()}, (len(u), len(v))


def pixels(x):
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.00001:
        raise ValueError("Expected finite RGB in [-1,1]")
    return np.rint((x.astype(np.float64) + 1) * 127.5).clip(0, 255).astype("u1")


def nearest(q, gallery, subsets, block=750):
    """Distances in raw 8-bit units. With integer inputs all dot products are exact in f64."""
    x = np.ascontiguousarray(q, dtype=np.float64) - 128.
    nx = np.einsum("ij,ij->i", x, x)
    best = {k: (np.full(len(q), np.inf), np.full(len(q), -1, dtype=int)) for k in subsets}
    ids = np.arange(len(q))
    for start in range(0, len(gallery), block):
        g = np.ascontiguousarray(gallery[start:start + block], dtype=np.float64) - 128.
        d = x @ g.T
        d *= -2
        d += nx[:, None]
        d += np.einsum("ij,ij->i", g, g)
        for k, mask in subsets.items():
            take = (None if mask is None else np.flatnonzero(mask[start:start + len(g)]))
            if take is not None and len(take) == 0:
                continue
            j = d.argmin(1) if take is None else take[d[:, take].argmin(1)]
            dmin = d[ids, j]
            dist, index = best[k]
            replace = dmin < dist
            dist[replace] = dmin[replace]
            index[replace] = start + j[replace]
    for dist, index in best.values():
        if (index < 0).any() or (dist < -1e-5).any():
            raise ValueError("Invalid retrieval")
        np.maximum(dist, 0, out=dist)
    return best


def binom_interval(k, n):
    return [0. if k == 0 else float(beta.ppf(.025, k, n - k + 1)),
            1. if k == n else float(beta.ppf(.975, k + 1, n - k))]


def pair_features(ids, valid):
    n, b = ids.shape
    lhs, rhs = np.triu_indices(b, 1)
    within = (valid[:, lhs] & valid[:, rhs] & (ids[:, lhs] == ids[:, rhs])).mean(1)
    same = ids[:, :, None, None] == ids[None, None, :, :]
    both = valid[:, :, None, None] & valid[None, None, :, :]
    cross = (same & both).mean((1, 3))
    np.fill_diagonal(cross, 0)
    return within, cross


def pair_curve(within, cross, counts):
    n = within.size
    denom = n**2 - (counts**2).sum(axis=1)
    if (denom == 0).any():
        raise ValueError("Cross-root chance requires at least two distinct roots")
    a = counts @ within / n
    chance = ((counts @ cross) * counts).sum(1) / denom
    return a, chance, a - chance


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def js(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def run():
    train, yt, test, ye = dataset()
    splits, unique_n = split(train, yt, test, ye)
    images, meta, slices = [], [], {}
    def add(group, x, details):
        if len(x) != len(details):
            raise ValueError(group)
        offset = len(meta)
        images.append(x.reshape(len(x), -1))
        meta.extend((group, *v) for v in details)
        slices[group] = slice(offset, len(meta))

    for group in ("calibration", "audit"):
        idx = splits[group]
        add(group, test[idx], [(int(i), -1, -1, -1) for i in idx])
    rng = np.random.default_rng(P["split_seed"] + 1)
    pos = rng.choice(splits["matched_train"], P["positive_control_n"], replace=False)
    add("copy_control", train[pos], [(int(i), -1, -1, -1) for i in pos])
    perturbed = np.clip(train[pos].astype("i2") + rng.choice([-1, 1], size=train[pos].shape), 0, 255)
    add("perturbed_control", perturbed, [(int(i), -1, -1, -1) for i in pos])
    for group in ("small50", "native1000", "large50"):
        with np.load(SRC / (group + ".npz")) as data:
            seed = data["root_seed"]
            np.testing.assert_array_equal(seed, np.arange(813000, 813064))
            add(group, pixels(data["final"]), [(-1, int(s), -1, -1) for s in seed])
    with np.load(SRC / "branches.npz") as data:
        times, roots = data["times"], data["roots"]
        np.testing.assert_array_equal(times, P["times"])
        np.testing.assert_array_equal(roots, np.arange(64))
        for i, t in enumerate(times):
            group = f"branch_{t}"
            imgs = pixels(data["final"][i])
            assert imgs.shape[:2] == (64, 4)
            add(group, imgs.reshape(-1, 3072), [(-1, int(seed[r]), int(t), b)
                                                for r in roots for b in range(4)])
    all_x = np.concatenate(images)
    matched = np.zeros(len(train), dtype=bool)
    matched[splits["matched_train"]] = True
    result = nearest(all_x, train, {"full": None, "matched": matched})
    full_d, full_id = result["full"]
    train_d, train_id = result["matched"]
    holdset = splits["test_gallery"]
    hold_d, hold_loc = nearest(all_x, test[holdset], {"hold": None})["hold"]
    hold_id = holdset[hold_loc]
    # Independent subtraction reference for unrounded aligned images; checks entire train gallery.
    for i in [0, slices["audit"].start, slices["small50"].start, slices["branch_60"].stop - 1]:
        d = np.concatenate([np.square(block.astype("i4") - all_x[i].astype("i4")).sum(1)
                            for block in np.array_split(train, 125)])
        assert d.min() == full_d[i] and d.argmin() == full_id[i]
    cutoff = int(np.sort(full_d[slices["calibration"]])[int(
        np.floor(P["low_tail"] * (len(splits["calibration"]) + 1))) - 1])
    ok = full_d <= cutoff
    scale = np.sqrt(3072) * 255
    states, state_rows = {}, []
    # Use the same float32 linear-beta scheduler coefficients as the source.
    import torch
    sched = json.loads((DATA / "scheduler_config.json").read_text())
    assert sched["beta_schedule"] == "linear" and sched["trained_betas"] is None
    abar = torch.cumprod(1 - torch.linspace(sched["beta_start"], sched["beta_end"],
                                           sched["num_train_timesteps"], dtype=torch.float32), 0).numpy()
    with np.load(SRC / "branch_states.npz") as f:
        np.testing.assert_array_equal(f["times"], times)
        np.testing.assert_array_equal(f["roots"], roots)
        x_t = f["states"].reshape(4, 64, -1).astype(np.float64)
    a_t = np.sqrt(abar[times].astype(np.float64))
    equiv = ((x_t / a_t[:, None, None] + 1) * 127.5).reshape(-1, 3072)
    sd, si = nearest(equiv, train, {"full": None})["full"]
    for i, t in enumerate(times):
        j = si.reshape(4, 64)[i]
        distance = np.sqrt(sd.reshape(4, 64)[i] / 3072) * (a_t[i] / 127.5)
        direct = train[j].astype(np.float64) / 127.5 - 1
        np.testing.assert_allclose(distance, np.sqrt(((x_t[i] - a_t[i] * direct)**2).mean(1)),
                                   rtol=1e-11, atol=1e-11)
        end = full_id[slices["small50"]]
        for r in roots:
            state_rows.append(dict(root_seed=int(seed[r]),t=int(t),alpha_bar=float(abar[t]),
                                   train_id=int(j[r]),state_rms=float(distance[r]),final_train_id=int(end[r]),
                                   agrees_with_final=int(j[r] == end[r])))
        states[str(t)] = int((j == end).sum())
    per = []
    for i, (group, src_id, root, t, b) in enumerate(meta):
        per.append(dict(group=group, source_image_id=src_id, root_seed=root, t=t, branch=b,
                        train50k_nn=int(full_id[i]), train50k_sse=int(full_d[i]),
                        train50k_rms=float(np.sqrt(full_d[i]) / scale), within_cutoff=int(ok[i]),
                        matched_train_nn=int(train_id[i]), matched_train_sse=int(train_d[i]),
                        matched_test_nn=int(hold_id[i]), matched_test_sse=int(hold_d[i])))
    groups = {}
    for group, sl in slices.items():
        total = sl.stop - sl.start
        hits = int(ok[sl].sum())
        one_per_root = group in ("small50", "native1000", "large50", "audit")
        groups[group] = dict(n=total, close=hits, exact=int((full_d[sl] == 0).sum()),
            close_rate=hits/total, close_rate_interval=binom_interval(hits, total) if one_per_root else None,
            median_full_train_rms=float(np.median(np.sqrt(full_d[sl]) / scale)),
            matched_train_closer=int((train_d[sl] < hold_d[sl]).sum()),
            matched_distance_ties=int((train_d[sl] == hold_d[sl]).sum()))
    assert groups["copy_control"]["exact"] == len(pos) and groups["perturbed_control"]["close"] == len(pos)
    assert np.array_equal(full_id[slices["perturbed_control"]],pos)
    branch, contrasts = [], {}
    draws = np.random.default_rng(P["bootstrap_seed"]).multinomial(
        len(roots), np.full(len(roots), 1/len(roots)), size=P["bootstrap_repetitions"])
    counts = np.vstack([np.ones(len(roots), dtype=int), draws])
    for name in ("same_index", "same_index_and_both_close"):
        curves = []
        for t in times:
            sl = slices[f"branch_{t}"]
            ids = full_id[sl].reshape(64, 4)
            val = ok[sl].reshape(64, 4) if name.endswith("close") else np.ones_like(ids, dtype=bool)
            curves.append(pair_curve(*pair_features(ids, val), counts))
            a, chance, excess = curves[-1]
            branch.append(dict(measure=name,t=int(t),roots=len(roots),
                 matched_pairs=int(round(a[0] * 64 * 6)),pairs=64*6,
                 within_root=float(a[0]),between_root=float(chance[0]),excess=float(excess[0])))
        delta = curves[-1][-1] - curves[0][-1]
        contrasts[name] = dict(late_minus_early_excess=float(delta[0]),
                               root_bootstrap_95=np.quantile(delta[1:], [.025, .975]).tolist())
    splits_rows = [dict(role=k, dataset=("train" if k=="matched_train" else "test"), index=int(i),
                        label=int((yt if k=="matched_train" else ye)[i])) for k, v in splits.items() for i in v]
    inputs = [SRC / (s + ".npz") for s in ("small50", "native1000", "large50", "branches", "branch_states")]
    inputs.extend((DATA/"scheduler_config.json", DATA/"cifar-10-binary.tar.gz"))
    result = dict(protocol_sha256=digest(HERE / "protocol.json"), dataset_unique_train=unique_n[0],
              dataset_unique_test_excluding_train=unique_n[1], cutoff_raw_squared_distance=cutoff,
              cutoff_rgb_rms=float(np.sqrt(cutoff)/scale), groups=groups, branch_contrasts=contrasts,
              state_nn_matches_final_out_of_64=states,
              inputs_sha256={str(p.relative_to(BASE)): digest(p) for p in inputs})
    return {"metrics.json": js(result), "nearest_per_image.csv": table(per),
            "split_indices.csv": table(splits_rows), "branch_pairs.csv": table(branch),
            "state_indices.csv": table(state_rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute all searches and statistics read-only")
    args = parser.parse_args()
    for name, value in run().items():
        path = HERE / name
        if args.verify:
            if not path.exists() or value != path.read_text():
                raise ValueError(f"Recomputation differs: {name}")
        else:
            path.write_text(value)
    print("Verified exhaustive retrieval and statistics." if args.verify else "Saved all experimental outputs.")


if __name__ == "__main__":
    main()
