"""Run or fully replay the fixed readout and activation intervention."""
import argparse
import csv
import io
import json
import platform
import sys
sys.dont_write_bytecode = True

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits
from train import HERE, BASE, P, inputs, checkpoint, sha
from diffusion import Schedule, TinyDenoiser, make_shapes, sample
from run_demo import extract, fit_probe
from shape_scores import fit_image_evaluators


def text_table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def interval(unit_values, draws):
    unit_values = np.asarray(unit_values, dtype=np.float64)
    boot = unit_values[draws].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(mean=float(unit_values.mean()), ci95_low=float(lo), ci95_high=float(hi))


def matched_pair_values(per_image):
    """Last axis is the image. Average noise repeats then matched shape pairs."""
    return np.asarray(per_image).reshape(-1, P["test_images"] // 2, 2).mean(axis=(0, 2))


def assert_new_test(data, x, y):
    assert np.array_equal(y.reshape(-1, 2), np.tile([0, 1], (len(x)//2, 1)))
    archived = {row.tobytes() for split in ("train", "validation", "test")
                for row in data[f"{split}_images"]}
    unique = {row.tobytes() for row in x}
    assert len(unique) == len(x) and not unique & archived


@torch.no_grad()
def edits(net, schedule, data):
    X = torch.from_numpy(data["train_images"])
    y = data["train_labels"]
    times = torch.full((len(X),), 16, dtype=torch.long)
    gen = torch.Generator().manual_seed(P["direction_train_seed"])
    feats = []
    for _ in range(4):
        eps = torch.randn((len(X)//2, X.shape[1]), generator=gen).repeat_interleave(2, dim=0)
        feats.append(net(schedule.add_noise(X, times, eps), times, schedule.steps)[1]["h2"].numpy())
    h = np.mean(feats, axis=0)
    delta = h[y == 1].mean(0) - h[y == 0].mean(0)
    delta = delta / np.linalg.norm(delta)
    scale = np.std(h @ delta)
    vectors = [delta]
    for rs in P["random_direction_seeds"]:
        v = np.random.default_rng(rs).normal(size=delta.shape).astype(np.float32)
        vectors.append(v / np.linalg.norm(v))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-5)
    def endpoint(v, strength):
        return sample(net, schedule, P["edit_roots"], P["edit_root_batch_seed"],
                      edit={"direction": torch.from_numpy(v), "strength": strength * float(scale),
                            "window": P["edit_window"]})[0].numpy()
    base = sample(net, schedule, P["edit_roots"], P["edit_root_batch_seed"])[0].numpy()
    np.testing.assert_array_equal(endpoint(vectors[0], 0), base)
    return base, np.stack([[endpoint(v, dose) for dose in P["edit_endpoints"]] for v in vectors]), np.stack(vectors), scale


def run():
    data = inputs()
    seeds = [P["reference_seed"], *P["new_training_seeds"]]
    x, y = make_shapes(P["test_images"], 12, P["test_seed"])
    assert_new_test(data, x, y)
    evaluator = fit_image_evaluators(data["train_images"], data["train_labels"],
                                     data["validation_images"], data["validation_labels"])
    schedule = Schedule(64)
    arrays = dict(test_labels=y, seeds=np.array(seeds),
                  times=np.array(P["timesteps"]), noise_seeds=np.array(P["test_noise_seeds"]))
    checkpoint_rows, probe_rows = [], []
    for seed in seeds:
        ckpt_path = checkpoint(seed)
        ck = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        assert ck["config"]["seed"] == seed and ck["config"]["train_steps"] == P["training_steps"]
        assert ck["curve"][-1]["step"] == P["training_steps"]
        if seed != seeds[0]:
            assert ck["config"]["data_seed"] == seeds[0]
        state = TinyDenoiser()
        state.load_state_dict(ck["model"])
        state.eval()
        best = min(ck["curve"], key=lambda z: z["val_mse"])
        assert best["val_mse"] == ck["validation_mse"]
        checkpoint_rows.append(dict(seed=seed, path=str(ckpt_path.relative_to(BASE)),
                                    sha256=sha(ckpt_path), step_selected=best["step"],
                                    validation_mse=best["val_mse"]))
        scores = []
        for t in P["timesteps"]:
            def feats(split, seed_offset):
                return extract(state, schedule, data[f"{split}_images"], t, seed_offset + t)["h2"]
            vf, c, probe = fit_probe(feats("train", P["probe_train_noise_seed"]), data["train_labels"],
                                     feats("validation", P["probe_validation_noise_seed"]), data["validation_labels"])
            row = np.stack([probe.decision_function(extract(state, schedule, x, t, rs+t)["h2"])
                            for rs in P["test_noise_seeds"]])
            scores.append(row)
            probe_rows.append(dict(training_seed=seed, t=t, selected_C=c, validation_macro_f1=vf))
        arrays[f"readout_score_{seed}"] = np.stack(scores)
        base, endpoints, vectors, scale = edits(state, schedule, data)
        arrays.update({f"baseline_{seed}":base, f"endpoints_{seed}":endpoints,
                       f"directions_{seed}":vectors,f"scale_{seed}":np.asarray(scale)})
        for key, ev in evaluator.items():
            s = ev.predict_proba(endpoints.reshape(-1, x.shape[1]))[:, 1]
            arrays[f"edit_scores_{key}_{seed}"] = s.reshape(4, 2, P["edit_roots"])
            arrays[f"neutral_scores_{key}_{seed}"] = ev.predict_proba(base)[:, 1]
    if len({r["sha256"] for r in checkpoint_rows}) != len(seeds):
        raise ValueError("Identical checkpoints")
    return arrays, checkpoint_rows, probe_rows


def summarize(a):
    readouts, readout_tests, pair_tests, edit_rows, edit_tests, edit_pairs = [], [], [], [], [], []
    ntest, nroot = len(a["test_labels"]), P["edit_roots"]
    boot = np.random.default_rng(P["bootstrap_seed"])
    shape_draws = boot.integers(0, ntest//2, size=(P["bootstrap_draws"], ntest//2))
    root_draws = boot.integers(0, nroot, size=(P["bootstrap_draws"], nroot))
    y = a["test_labels"]
    ref, *other = a["seeds"].tolist()
    for ti, t in enumerate(a["times"].tolist()):
        predictions, correct = {}, {}
        for s in a["seeds"].tolist():
            scores = a[f"readout_score_{s}"][ti]
            pred = scores > 0
            predictions[s], correct[s] = pred, pred == y
            readout_tests.append(dict(training_seed=s, t=t, **interval(matched_pair_values(correct[s]), shape_draws)))
            for j, rs in enumerate(P["test_noise_seeds"]):
                for i in range(ntest):
                    readouts.append(dict(training_seed=s, t=t, noise_seed=rs+t, image=i,
                                         pair=i//2, label=int(y[i]), logit_square=scores[j,i], prediction=int(pred[j,i])))
        for s in other:
            delta = correct[s].astype(float) - correct[ref]
            for measure, vals in (("accuracy_difference",delta),("prediction_agreement",predictions[s]==predictions[ref])):
                pair_tests.append(dict(training_seed=s, reference_seed=ref, t=t, measure=measure,
                                       **interval(matched_pair_values(vals), shape_draws)))
    for evaluator in ("logistic","knn"):
        contrasts = {}
        for s in a["seeds"].tolist():
            scores = a[f"edit_scores_{evaluator}_{s}"]
            delta = scores[:,1,:] - scores[:,0,:]
            contrasts[s] = delta[0] - delta[1:].mean(axis=0)
            edit_tests.append(dict(training_seed=s, evaluator=evaluator, **interval(contrasts[s], root_draws),
                                   candidate_delta=float(delta[0].mean()), random_mean_delta=float(delta[1:].mean())))
            for i in range(nroot):
                edit_rows.append(dict(training_seed=s, evaluator=evaluator, root=i,
                                      p_square_neutral=a[f"neutral_scores_{evaluator}_{s}"][i],
                                      candidate_delta=delta[0,i], random1=delta[1,i], random2=delta[2,i],
                                      random3=delta[3,i], contrast=contrasts[s][i]))
        for s in other:
            edit_pairs.append(dict(training_seed=s, reference_seed=ref, evaluator=evaluator,
                                   **interval(contrasts[s] - contrasts[ref], root_draws)))
    return {"readout_per_image.csv":readouts,"readout_accuracy.csv":readout_tests,
            "readout_paired.csv":pair_tests,"edit_per_root.csv":edit_rows,
            "edit_contrasts.csv":edit_tests,"edit_paired.csv":edit_pairs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="fully replay all scores, endpoints and statistics, no writes")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        arrays, cr, pr = run()
        tables = summarize(arrays)
    tables.update({"checkpoints.csv":cr,"probe_selection.csv":pr})
    bundle = HERE / "raw.npz"
    manifest_file = HERE / "manifest.json"
    if args.verify:
        with np.load(bundle) as stored:
            assert set(stored.files) == set(arrays)
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, stored[key], err_msg=key)
        for name, table in tables.items():
            assert (HERE / name).read_text() == text_table(table), name
        manifest = json.loads(manifest_file.read_text())
        for name, digest in manifest["sha256"].items():
            assert sha(HERE / name) == digest, name
        print("full replay matched every saved decision score, endpoint image, direction, interval and checkpoint fingerprint")
    else:
        np.savez_compressed(bundle, **arrays)
        for name, table in tables.items():
            (HERE / name).write_text(text_table(table))
        names = ["protocol.json","raw.npz",*tables]
        manifest_file.write_text(json.dumps(dict(sha256={f:sha(HERE/f) for f in names},
            code_sha256={f:sha(HERE/f) for f in ("train.py","replicate.py")},
            python=platform.python_version(), numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,
            commands=["../.venv/bin/python -B train.py --seed 107","../.venv/bin/python -B train.py --seed 271",
                      "../.venv/bin/python -B replicate.py","../.venv/bin/python -B replicate.py --verify"],
            denominator="conditional bootstrap; 400 shared-geometry clusters or 200 common generation roots; 3 trained weights summarized separately"),
            indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
