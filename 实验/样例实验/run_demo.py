"""Run the complete small image-diffusion representation experiment on CPU."""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import tempfile

# All generated caches stay inside the experiment workspace.
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from shape_scores import agreement, background_check, bootstrap_mean, fit_image_evaluators
from diffusion import Schedule, TinyDenoiser, sample
from shape_data import dataset_sha256, make_splits
from tsne_projection import MANIFEST, write_projection

COLORS = ["#287bb5", "#e08231"]
LABELS = ["Circle", "Square"]


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("diffusion.py", "run_demo.py", "shape_data.py")}


def training_sources_compatible(stored: dict | None, current: dict[str, str]) -> bool:
    """Recognize reviewed runner revisions that share the archived training code."""
    files = {"diffusion.py", "run_demo.py"}
    if not isinstance(stored, dict) or set(current) != files | {"shape_data.py"}:
        return False
    if stored == current:
        return True
    if set(stored) != files:
        return False
    diffusion = "67deecb6a0654fd504c7cfb6589a3c5903ef77d663aac2c67641aeac4ad35392"
    # Older checkpoints predate the split generator. Only reuse with its reviewed version.
    generator = "8807d753861517132be3e17088d7faca8fe316a8f447f87ca3d1ef84e1d99b94"
    archived_runners = (
        "ce9e47c0b8517a35c15d7fe4e6e8a1091b4723faba4f8e44b4527858890e2128",  # original training
        "c1a1a03d440a6a516436b5460aeb051d0793ba737799bd4dd1c811e0418c2150",  # shape evaluator update
        "0738f557b55b06d7510d6a96345892b316f427acb383a5cbb2770106e94ca7d7",  # t-SNE update
        "f6447f9e5726c7774d71e3caa09ed7278c77b824ebf87177f82710372d485fa0",  # before in-memory splits
    )
    return (stored["diffusion.py"] == current["diffusion.py"] == diffusion
            and current["shape_data.py"] == generator and stored["run_demo.py"] in archived_runners)


def fit_probe(train, ytrain, valid, yvalid):
    """Fit scaling on train only, select regularization on validation only."""
    candidates = []
    for c in (0.01, 0.1, 1.0, 10.0):
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        probe.fit(train, ytrain)
        score = f1_score(yvalid, probe.predict(valid), average="macro")
        candidates.append((score, c, probe))
    return max(candidates, key=lambda item: (item[0], -item[1]))


@torch.no_grad()
def extract(model, schedule, images, timestep, seed):
    rng = torch.Generator().manual_seed(seed)
    clean = torch.from_numpy(images)
    times = torch.full((len(clean),), timestep, dtype=torch.long)
    noise = torch.randn(clean.shape, generator=rng)
    noisy = schedule.add_noise(clean, times, noise)
    result = {"x_t": noisy.numpy()}
    chunks = {key: [] for key in ("h1", "h2", "h3")}
    for offset in range(0, len(clean), 256):
        _, hidden = model(noisy[offset:offset + 256], times[offset:offset + 256], schedule.steps)
        for key, value in hidden.items():
            chunks[key].append(value.numpy())
    result.update({key: np.concatenate(value) for key, value in chunks.items()})
    return result


def image_grid(images, side, rows, cols, title, path, captions=None):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.5), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(images):
            ax.imshow(np.asarray(images[i]).reshape(side, side), cmap="gray", vmin=-1, vmax=1,
                      interpolation="nearest")
            if captions:
                ax.set_title(captions[i], fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=170)
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def train_denoiser(model, ema, schedule, images, valid, config, out, training_sources):
    torch.manual_seed(config["seed"] + 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    clean = torch.from_numpy(images)
    generator = torch.Generator().manual_seed(config["seed"] + 11)
    validation_rng = torch.Generator().manual_seed(config["seed"] + 12)
    val_clean = torch.from_numpy(valid[:256])
    val_times = torch.randint(schedule.steps, (len(val_clean),), generator=validation_rng)
    val_noise = torch.randn(val_clean.shape, generator=validation_rng)
    val_noisy = schedule.add_noise(val_clean, val_times, val_noise)
    curve, interval_losses = [], []
    best_loss, best_state = float("inf"), None
    begin = time.perf_counter()
    model.train()
    for step in range(1, config["train_steps"] + 1):
        ids = torch.randint(len(clean), (128,), generator=generator)
        x = clean[ids]
        times = torch.randint(schedule.steps, (len(x),), generator=generator)
        noise = torch.randn(x.shape, generator=generator)
        noisy = schedule.add_noise(x, times, noise)
        predicted, _ = model(noisy, times, schedule.steps)
        loss = (predicted - noise).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for averaged, live in zip(ema.parameters(), model.parameters()):
                averaged.lerp_(live, 0.005)
        interval_losses.append(float(loss.detach()))
        if step % 250 == 0 or step == config["train_steps"]:
            with torch.no_grad():
                eps, _ = ema(val_noisy, val_times, schedule.steps)
                val_loss = float((eps - val_noise).square().mean())
            row = {"step": step, "train_mse": float(np.mean(interval_losses)), "val_mse": val_loss}
            curve.append(row)
            interval_losses = []
            print(f"train {step}/{config['train_steps']} MSE={row['train_mse']:.4f} "
                  f"validation={val_loss:.4f} elapsed={time.perf_counter()-begin:.1f}s", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(ema.state_dict())
    ema.load_state_dict(best_state)
    checkpoint = {
        "config": config, "model": ema.state_dict(), "live_model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "train_generator_state": generator.get_state(),
        "curve": curve, "validation_mse": best_loss,
        "training_source_sha256": training_sources,
    }
    torch.save(checkpoint, out / "checkpoint.pt")
    return curve, best_loss


def plot_training(curve, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot([r["step"] for r in curve], [r["train_mse"] for r in curve], label="Training, block mean")
    ax.plot([r["step"] for r in curve], [r["val_mse"] for r in curve], label="Validation, fixed noise")
    ax.axhline(1, color="gray", ls="--", label="Zero noise predictor: expected MSE=1")
    ax.set(xlabel="Training step", ylabel="Noise prediction MSE", title="A real unconditional DDPM training run")
    ax.legend(fontsize=8)
    save_figure(fig, out, "01_training")


def analyze_features(model, random_model, schedule, splits, config, out):
    times = [0, 8, 16, 24, 40, 63]
    features, records, probes = {}, [], {}
    for t in times:
        print(f"extract features and fit probes: t={t}", flush=True)
        by_split = {}
        for offset, (split, (images, labels)) in enumerate(splits.items()):
            seed = config["seed"] + 1000 + offset * 100 + t
            values = extract(model, schedule, images, t, seed)
            random_values = extract(random_model, schedule, images, t, seed)
            values["random_h2"] = random_values["h2"]
            by_split[split] = values
            features.update({f"{split}_t{t}_{key}": value for key, value in values.items()})
        for key in ("x_t", "h1", "h2", "h3", "random_h2"):
            val_score, c, probe = fit_probe(
                by_split["train"][key], splits["train"][1],
                by_split["validation"][key], splits["validation"][1],
            )
            prediction = probe.predict(by_split["test"][key])
            knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
            knn.fit(by_split["train"][key], splits["train"][1])
            records.append({
                "t": t, "log_snr": float(torch.log(schedule.alpha_bar[t] / (1 - schedule.alpha_bar[t]))),
                "representation": key, "C": c, "validation_f1": val_score,
                "test_accuracy": float(accuracy_score(splits["test"][1], prediction)),
                "test_macro_f1": float(f1_score(splits["test"][1], prediction, average="macro")),
                "knn_accuracy": float(accuracy_score(splits["test"][1], knn.predict(by_split["test"][key]))),
            })
            probes[(t, key)] = probe
    # Keep noisy inputs only for the in-memory pixel baseline and PCA plots.
    np.savez_compressed(out / "features.npz", **{k: v for k, v in features.items() if not k.endswith("_x_t")})
    with (out / "probe_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rng = np.random.default_rng(config["seed"] + 101)
    permutation = rng.permutation(splits["train"][1])
    _, _, shuffled_probe = fit_probe(
        features["train_t16_h2"], permutation,
        features["validation_t16_h2"], splits["validation"][1],
    )
    shuffled_f1 = float(f1_score(splits["test"][1], shuffled_probe.predict(features["test_t16_h2"]), average="macro"))
    order = ("x_t", "h1", "h2", "h3", "random_h2")
    heat = np.array([[next(r["test_macro_f1"] for r in records if r["t"] == t and r["representation"] == key)
                      for t in reversed(times)] for key in order])
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(heat, vmin=0.4, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(times)), [str(t) for t in reversed(times)])
    ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(times)):
            ax.text(j, i, f"{heat[i,j]:.2f}", ha="center", va="center",
                    color="white" if heat[i,j] > 0.8 else "black", fontsize=10)
    ax.set(xlabel="Forward time t (generation moves left to right)", title="Held-out linear-probe macro-F1")
    fig.colorbar(im, ax=ax, label="Macro-F1 (binary accuracy chance = 0.50)")
    save_figure(fig, out, "03_probe_heatmap")
    chosen_times = [63, 24, 0]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for row, key in enumerate(("x_t", "h2", "random_h2")):
        combined_train = np.concatenate([features[f"train_t{t}_{key}"] for t in chosen_times])
        transform = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=config["seed"]))
        transform.fit(combined_train)
        positions = [transform.transform(features[f"test_t{t}_{key}"]) for t in chosen_times]
        all_positions = np.concatenate(positions)
        limits = [(float(all_positions[:, d].min() - 1), float(all_positions[:, d].max() + 1)) for d in (0, 1)]
        for col, (t, xy) in enumerate(zip(chosen_times, positions)):
            ax = axes[row, col]
            for label in (0, 1):
                ids = splits["test"][1] == label
                ax.scatter(xy[ids, 0], xy[ids, 1], s=8, alpha=0.55, color=COLORS[label], label=LABELS[label])
            ax.set(xlim=limits[0], ylim=limits[1], title=f"{key}, t={t}", xlabel="PC1", ylabel="PC2")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("PCA: one train-fitted coordinate system per representation, shared across time", fontsize=11)
    save_figure(fig, out, "04_pca")
    write_projection(out, out, config["seed"], splits)
    return records, shuffled_f1, features


TIMES = (63, 40, 24, 16, 8, 0)
STRENGTHS = (-3.0, -1.5, 0.0, 1.5, 3.0)


def branching(model, schedule, config, out):
    n, branches = config["origins"], config["branches"]
    _, root_states = sample(model, schedule, n, seed=config["seed"] + 2000)
    for t in TIMES:
        initial = root_states[t].repeat_interleave(branches, dim=0)
        outputs, _ = sample(model, schedule, len(initial), seed=config["seed"] + 3000 + t,
                            start=initial, start_t=t)
        np.savez_compressed(out / f"branches_t{t}.npz", start=root_states[t].numpy(), outputs=outputs.numpy())


def score_branches(models, config, raw, out):
    n, branches = config["origins"], config["branches"]
    times = TIMES
    records, displays, captions = [], [], []
    for t in times:
        name = f"branches_t{t}.npz"
        with np.load(raw / name) as archive:
            images, starts = archive["outputs"], archive["start"]
        groups = images.reshape(n, branches, -1)
        i, j = np.triu_indices(branches, k=1)
        mse = float(((groups[:, i] - groups[:, j]) ** 2).mean(dtype=np.float64))
        labels = {key: model.predict(images).reshape(n, branches) for key, model in models.items()}
        records.append({"t": t, "branch_pixel_mse": mse, **agreement(labels["logistic"], config["seed"]+t),
                        "knn": agreement(labels["knn"], config["seed"]+t)})
        np.savez_compressed(out / name, start=starts, outputs=images,
                            predicted_labels=labels["logistic"], knn_labels=labels["knn"])
        if t in (63, 24, 8, 0):
            displays.extend(images[:branches])
            captions.extend([f"t={t}: {LABELS[label]}" for label in labels["logistic"][0]])
    image_grid(displays, config["side"], 4, 4, "Same state, independent future noise; labels are classifier predictions",
               out / "07_branch_examples.png", captions)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(times))
    mean = np.array([r["class_agreement"] for r in records])
    ci = np.array([r["ci95"] for r in records])
    axes[0].plot(x, mean, "o-", label="Logistic: same class")
    axes[0].fill_between(x, ci[:, 0], ci[:, 1], alpha=0.2)
    axes[0].plot(x, [r["chance_from_marginal"] for r in records], "--", label="Logistic: chance")
    axes[0].plot(x, [r["knn"]["class_agreement"] for r in records], "s-", label="5-NN: same class")
    axes[0].plot(x, [r["knn"]["chance_from_marginal"] for r in records], ":", label="5-NN: chance")
    axes[0].set(ylim=(0.4, 1.03), ylabel="Agreement probability", title="Class commitment (1000 root bootstraps)")
    axes[0].legend(fontsize=8)
    axes[1].plot(x, [r["branch_pixel_mse"] for r in records], "o-", c="#e08231")
    axes[1].set(ylabel="Paired branch pixel MSE", title="Remaining output variation")
    for ax in axes:
        ax.set_xticks(x, [str(t) for t in times])
        ax.set_xlabel("Forward time t (generation moves left to right)")
    save_figure(fig, out, "06_branching")
    return records


def image_moments(images, side):
    weights = np.clip((images.reshape(-1, side, side) + 1) / 2, 0, 1)
    yy, xx = np.mgrid[:side, :side]
    area = weights.sum(axis=(1, 2)).clip(1e-6)
    center = np.stack([(weights * xx).sum(axis=(1, 2)) / area,
                       (weights * yy).sum(axis=(1, 2)) / area], axis=1)
    return center, area


@torch.no_grad()
def interventions(model, schedule, splits, config, out):
    # Prespecified h2 at t=16, native activation units; no test-set selection.
    train = torch.from_numpy(splits["train"][0])
    labels = splits["train"][1]
    generator = torch.Generator().manual_seed(config["seed"] + 4000)
    direction_features = []
    for _ in range(4):
        paired_noise = torch.randn(len(train) // 2, train.shape[1], generator=generator).repeat_interleave(2, dim=0)
        times = torch.full((len(train),), 16, dtype=torch.long)
        noisy = schedule.add_noise(train, times, paired_noise)
        _, hidden = model(noisy, times, schedule.steps)
        direction_features.append(hidden["h2"].numpy())
    h = np.mean(direction_features, axis=0)
    direction = h[labels == 1].mean(0) - h[labels == 0].mean(0)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        raise RuntimeError("Training feature mean difference is zero; no usable intervention direction.")
    direction = direction / norm
    scale = float(np.std(h @ direction))
    rng = np.random.default_rng(config["seed"] + 4001)
    random_direction = rng.normal(size=direction.shape).astype(np.float32)
    random_direction /= np.linalg.norm(random_direction)
    n = config["edit_samples"]
    baseline, _ = sample(model, schedule, n, seed=config["seed"] + 5000)
    baseline = baseline.numpy()
    outputs_by_key, grid, captions = {}, [], []
    for kind, vector in (("semantic", direction), ("random_equal_norm", random_direction)):
        for strength in STRENGTHS:
            edited, _ = sample(model, schedule, n, seed=config["seed"] + 5000,
                               edit={"direction": torch.from_numpy(vector), "strength": strength * scale,
                                     "window": (12, 20)})
            images = edited.numpy()
            if strength == 0:
                np.testing.assert_array_equal(images, baseline)
            outputs_by_key[f"{kind}_{strength}"] = images
    # Prespecified first four seeds, all shown without success-based selection.
    shown = min(4, n)
    for sample_id in range(shown):
        for strength in STRENGTHS:
            grid.append(outputs_by_key[f"semantic_{strength}"][sample_id])
            captions.append(f"seed {sample_id}, strength {strength:+g}")
    image_grid(grid, config["side"], shown, 5, "Candidate h2 direction: positive = training square-minus-circle",
               out / "09_edit_examples.png", captions)
    np.savez_compressed(out / "intervention_outputs.npz", baseline=baseline,
                        semantic_direction=direction, random_direction=random_direction,
                        activation_scale=np.array(scale), **outputs_by_key)


def score_interventions(models, train, config, raw, out):
    records = []
    endpoint_scores = {}
    nearest = NearestNeighbors(n_neighbors=1).fit(train)
    seed = config["seed"] + 4002
    with np.load(raw / "intervention_outputs.npz") as archive:
        baseline = archive["baseline"]
        base_center, base_area = image_moments(baseline, config["side"])
        base_scores = {key: model.predict_proba(baseline)[:, 1] for key, model in models.items()}
        for kind in ("semantic", "random_equal_norm"):
            for strength in STRENGTHS:
                images = archive[f"{kind}_{strength}"]
                if strength == 0:
                    np.testing.assert_array_equal(images, baseline)
                centers, area = image_moments(images, config["side"])
                row = {"direction": kind, "strength": strength,
                       "centroid_shift_pixels": float(np.linalg.norm(centers-base_center, axis=1).mean()),
                       "relative_area_change": float((np.abs(area-base_area)/base_area).mean()),
                       "nearest_train_reference_rms": float(nearest.kneighbors(images)[0].mean()/np.sqrt(images.shape[1]))}
                for key, model in models.items():
                    scores = model.predict_proba(images)[:, 1]
                    delta = scores - base_scores[key]
                    stats = {"mean_square_probability": float(scores.mean()),
                             "square_fraction": float(model.predict(images).mean()),
                             "mean_probability_delta": float(delta.mean()), "delta_ci95": bootstrap_mean(delta, seed)}
                    if key == "logistic":
                        row.update(stats)
                    else:
                        row[key] = stats
                    if abs(strength) == 3:
                        endpoint_scores[key, kind, strength] = scores
                records.append(row)
    contrasts = {}
    for key in models:
        semantic = endpoint_scores[key, "semantic", 3] - endpoint_scores[key, "semantic", -3]
        random = endpoint_scores[key, "random_equal_norm", 3] - endpoint_scores[key, "random_equal_norm", -3]
        diff = semantic - random
        contrasts[key] = {"semantic_change": float(semantic.mean()), "random_change": float(random.mean()),
                          "difference": float(diff.mean()), "paired_ci95": bootstrap_mean(diff, seed)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for kind, color in (("semantic", "#287bb5"), ("random_equal_norm", "#e08231")):
        rows = [r for r in records if r["direction"] == kind]
        strengths = [r["strength"] for r in rows]
        axes[0].plot(strengths, [r["mean_square_probability"] for r in rows], "o-", c=color, label=kind)
        axes[1].plot(strengths, [r["centroid_shift_pixels"] for r in rows], "o-", c=color)
        axes[2].plot(strengths, [r["nearest_train_reference_rms"] for r in rows], "o-", c=color)
        axes[0].plot(strengths, [r["knn"]["mean_square_probability"] for r in rows], ":s", c=color, label=f"{kind} (5-NN)")
    axes[0].set(ylabel="Mean square score", title="Target-class score (not ground truth)", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel="Mean shift in pixels", title="Position change vs paired baseline")
    axes[2].set(ylabel="Mean nearest-reference pixel RMS", title="Distance to training shapes")
    for ax in axes:
        ax.set_xlabel("Intervention strength (matched activation norm)")
    save_figure(fig, out, "08_intervention")
    return records, contrasts


def score_outputs(summary, raw, out):
    config = summary["config"]
    splits = make_splits(config)
    inputs = json.loads((raw / MANIFEST).read_text(encoding="utf-8"))["input_sha256"]
    if dataset_sha256(splits) != inputs.get("generated_splits", inputs.get("dataset.npz")):
        raise ValueError("Regenerated shape data differs from the archived split")
    train, ytrain = splits["train"]
    valid, yvalid = splits["validation"]
    test, ytest = splits["test"]
    with np.load(raw / "generated.npz") as archive:
        images = archive["images"]
    models = fit_image_evaluators(train, ytrain, valid, yvalid)
    _, _, legacy = fit_probe(train, ytrain, valid, yvalid)
    diag = background_check({**models, "legacy_scaled": legacy}, train, test, ytest, images, config["seed"])
    diag["source_sha256"] = hashlib.sha256((ROOT / "shape_scores.py").read_bytes()).hexdigest()
    diag["runner_sha256"] = source_hashes()["run_demo.py"]
    labels = models["logistic"].predict(images)
    np.savez_compressed(out / "generated.npz", images=images, predicted_labels=labels,
                        knn_labels=models["knn"].predict(images))
    image_grid(images[:20], config["side"], 4, 5, "DDPM samples with raw-pixel logistic predictions",
               out / "02_generated.png", [LABELS[i] for i in labels[:20]])
    summary["evaluation"] = diag
    summary["clean_evaluator_test_macro_f1"] = diag["metrics"]["logistic"]["clean_macro_f1"]
    summary["generated_square_fraction"] = float(labels.mean())
    summary["branching"] = score_branches(models, config, raw, out)
    summary["interventions"], summary["endpoint_contrasts"] = score_interventions(models, train, config, raw, out)


def publish_scores(summary, raw):
    # All raw inputs must score successfully before replacing the published reports or labels.
    with tempfile.TemporaryDirectory(dir=raw) as temp:
        staged = Path(temp)
        with threadpool_limits(limits=2):
            score_outputs(summary, raw, staged)
        (staged / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        report(summary, raw, staged)
        for path in staged.iterdir():
            path.replace(raw / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--origins", type=int, default=120)
    parser.add_argument("--edit-samples", type=int, default=100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rescore", type=Path, metavar="DIR", help="Re-evaluate saved images without resampling.")
    mode.add_argument("--reuse", action="store_true", help="Reuse this run's validated checkpoint.")
    args = parser.parse_args()
    if args.rescore is not None:
        raw = args.rescore.resolve()
        summary = json.loads((raw / "summary.json").read_text())
        publish_scores(summary, raw)
        print(f"Rescored {raw} with raw-pixel logistic regression and 5-NN.")
        return
    if min(args.train_steps, args.origins, args.edit_samples) < 1:
        parser.error("Counts must be positive.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    config = {"side": 12, "width": 256, "diffusion_steps": 64, "train_steps": args.train_steps,
              "seed": args.seed, "train_images": 1600, "validation_images": 400, "test_images": 400,
              "origins": args.origins, "branches": 4, "edit_samples": args.edit_samples}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    begin = time.perf_counter()
    analysis_sources = source_hashes()
    checkpoint = None
    if args.reuse:
        # Reject incompatible reuse before replacing any successful run artifacts.
        checkpoint = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
        required = ("side", "width", "diffusion_steps", "train_steps", "seed", "train_images", "validation_images", "test_images")
        if any(checkpoint["config"][k] != config[k] for k in required):
            raise ValueError("Checkpoint training/data config differs; rerun without --reuse.")
        if not training_sources_compatible(checkpoint.get("training_source_sha256"), analysis_sources):
            raise ValueError("Checkpoint source provenance differs or is missing; rerun without --reuse.")
    splits = make_splits(config)
    schedule = Schedule(config["diffusion_steps"])
    live_model = TinyDenoiser(config["side"], config["width"])
    random_model = copy.deepcopy(live_model).eval()
    model = copy.deepcopy(live_model).eval()
    with threadpool_limits(limits=2):
        if args.reuse:
            model.load_state_dict(checkpoint["model"])
            curve, val_loss = checkpoint["curve"], checkpoint["validation_mse"]
        else:
            curve, val_loss = train_denoiser(live_model, model, schedule, splits["train"][0], splits["validation"][0], config, out, analysis_sources)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        plot_training(curve, out)
        generated, _ = sample(model, schedule, 200, seed=args.seed + 900)
        generated = generated.numpy()
        np.savez_compressed(out / "generated.npz", images=generated)
        nearest = NearestNeighbors(n_neighbors=1).fit(splits["train"][0])
        gen_rms = nearest.kneighbors(generated)[0][:, 0] / np.sqrt(generated.shape[1])
        real_rms = nearest.kneighbors(splits["test"][0])[0][:, 0] / np.sqrt(generated.shape[1])
        probe_records, shuffled_f1, _ = analyze_features(model, random_model, schedule, splits, config, out)
        branching(model, schedule, config, out)
        interventions(model, schedule, splits, config, out)
    summary = {"config": config, "versions": {"torch": torch.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
                                               "matplotlib": matplotlib.__version__},
               "device": "cpu", "elapsed_seconds_this_command": time.perf_counter() - begin,
               "training_validation_noise_mse": val_loss,
               "shuffled_label_probe_test_macro_f1": shuffled_f1,
               "generated_nearest_train_reference_rms_mean": float(gen_rms.mean()),
               "real_test_nearest_train_reference_rms_mean": float(real_rms.mean()),
               "probes": probe_records,
               "source_sha256": analysis_sources,
               "training_source_sha256": checkpoint["training_source_sha256"] if args.reuse else analysis_sources}
    publish_scores(summary, out)
    print(json.dumps({"completed": True, "elapsed_seconds": summary["elapsed_seconds_this_command"],
                      "validation_noise_mse": val_loss, "clean_evaluator_f1": summary["clean_evaluator_test_macro_f1"],
                      "generated_square_fraction": summary["generated_square_fraction"],
                      "result_dir": str(out)}, ensure_ascii=False), flush=True)


def report(summary, out, destination):
    rows = summary["probes"]
    selected = {(r["t"], r["representation"]): r["test_macro_f1"] for r in rows}
    c = summary["config"]
    diag = summary["evaluation"]
    metrics = diag["metrics"]
    projection_note = ("[投影复算清单](tsne_manifest.json) 记录输入、参数、软件版本和产物的 SHA-256。"
                       if (out / "tsne_manifest.json").is_file() else "此目录尚无投影复算清单。")
    if (out / "legacy_tsne" / "SHA256SUMS").is_file():
        projection_note += " 迁移前的[原图及校验值](legacy_tsne/SHA256SUMS)单独保留，其生成来源未完全确定。"
    lines = [
        "# 实际运行结果：小型图像 DDPM 的语义表示分析", "",
        "这是从头训练的无条件图像 DDPM，使用三层 MLP 预测噪声。标签没有输入扩散模型，也没有参与它的训练损失。",
        "训练图像为 12×12 灰度圆形/方形，同一对共享位置、尺寸和亮度，方形与圆形面积近似匹配。各划分独立生成，已核查没有像素完全重复。",
        f"训练/验证/测试为 {c['train_images']}/{c['validation_images']}/{c['test_images']} 张；{c['train_steps']} 次训练更新，64 个扩散步，CPU，固定种子 {c['seed']}。",
        "模型与采样的原始记录保存在本目录。本报告对固定图像重新评分。", "",
        "## 1. 训练与生成", "",
        f"最佳验证噪声 MSE：{summary['training_validation_noise_mse']:.4f}。零噪声预测器的期望 MSE 为 1；这证明训练改善了去噪，但不单独证明生成质量。",
        f"主评价器在原始像素上拟合逻辑回归，按验证集 macro-F1 从 C∈{{0.01, 0.1, 1, 10}} 选择 C={diag['selected_C']:g}，同分取较小 C。交叉检查使用原始像素欧氏距离的 5 近邻。两者只用干净训练图拟合。",
        f"以训练标准差小于 0.05 定义低方差背景，共 {diag['background_pixels']} 个像素。最小非零标准差为 {diag['minimum_nonzero_pixel_sd']:.2e}。生成图在这些位置相对训练均值的 RMS 为 {diag['generated_background_rms']:.3f}。",
        f"压力测试在有标签的测试图上只改动这些位置，加入标准差 0.06 的独立高斯噪声并裁剪至 [−1, 1]，种子 {diag['stress_seed']}。其余像素逐值保留。旧评价器的逐像素缩放会放大低方差背景的残差。", "",
        "| 形状评价器 | 干净测试准确率 | 背景扰动后准确率 | 同图改判率 | 生成图预测为方形 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, key in (("原像素逻辑回归（主）", "logistic"), ("原像素 5 近邻", "knn"), ("旧标准化逻辑回归（诊断）", "legacy_scaled")):
        r = metrics[key]
        lines.append(f"| {name} | {r['clean_accuracy']:.2%} | {r['background_noise_accuracy']:.2%} | {r['background_flip_fraction']:.2%} | {r['generated_square_count']}/{diag['n_generated']}（{r['generated_square_fraction']:.1%}） |")
    lines += ["", "旧评价器给出的类别偏置推断已撤回。"
        f"对同一批生成图逐张比较，逻辑回归与 5 近邻在 {diag['generated_disagreement_count']}/{diag['n_generated']} 张上判定不同"
        f"（{diag['generated_disagreement_count'] / diag['n_generated']:.1%}）。生成图没有人工真值，不能从分歧率判断哪种评价器更准确。", "",
        f"生成图片与训练参考图最近邻的平均像素 RMS：{summary['generated_nearest_train_reference_rms_mean']:.4f}；真实测试图与同一参考库的对应值：{summary['real_test_nearest_train_reference_rms_mean']:.4f}。",
        "最近邻距离是简单的形状分布诊断，低值可能来自生成质量好或过于接近参考图，不能单独证明泛化、记忆或完整分布覆盖。", "",
        "![训练曲线](01_training.png)", "![生成图像](02_generated.png)", "",
        "## 2. 内部语义读出", "",
        "在每个噪声水平，使用独立 train/validation/test 噪声。标准化仅拟合探针训练集，C 用验证集选择。下面是测试 macro-F1：", "",
        "| 前向时间 t | 带噪像素 x_t | h1 | h2 | h3 | 随机网络 h2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t in (63, 40, 24, 16, 8, 0):
        values = " | ".join(f"{selected[(t, k)]:.3f}" for k in ("x_t", "h1", "h2", "h3", "random_h2"))
        lines.append(f"| {t} | {values} |")
    lines += ["", f"t=16、h2 的训练标签置乱探针，测试 macro-F1：{summary['shuffled_label_probe_test_macro_f1']:.3f}。",
              "置乱是流程阴性对照；一次随机结果不保证严格等于 0.5。F1 的随机基线还受预测类别比例影响，0.5 是均衡二分类准确率的机会水平。",
              "本表检验可读性，不说明特征增加了输入信息。若随机网络或原始像素成绩也很高，说明这个简单形状任务本身容易；不能宣称只有扩散模型才具有语义。", "",
              "![探针热力图](03_probe_heatmap.png)", "![PCA](04_pca.png)", "![t-SNE](05_tsne.png)", "",
              "PCA 对每种表示使用跨时间共享的训练集坐标。t-SNE 在 t=24 和 t=0 分别用训练特征拟合标准化和 25 维 PCA，再对测试特征独立投影。标签仅用于着色，两图坐标不能直接比较。" + projection_note, "",
              "## 3. 真实反向轨迹的分叉", "",
              f"{c['origins']} 条原始生成轨迹，在各时刻复制为 4 个相同状态，再以独立后续噪声采样。同类概率按原始轨迹 bootstrap 得到 95% 区间。", "",
              "| t | 逻辑回归同类率 | 95% 区间 | 逻辑回归机会基线 | 5 近邻同类率 | 5 近邻机会基线 | 分支像素 MSE |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for r in summary["branching"]:
        lines.append(f"| {r['t']} | {r['class_agreement']:.3f} | {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | {r['chance_from_marginal']:.3f} | {r['knn']['class_agreement']:.3f} | {r['knn']['chance_from_marginal']:.3f} | {r['branch_pixel_mse']:.4f} |")
    by_time = {r["t"]: r for r in summary["branching"]}
    if by_time[8]["class_agreement"] > by_time[63]["class_agreement"] and (
        by_time[8]["knn"]["class_agreement"] > by_time[63]["knn"]["class_agreement"]
        and by_time[8]["ci95"][0] > by_time[8]["chance_from_marginal"]
        and by_time[8]["knn"]["ci95"][0] > by_time[8]["knn"]["chance_from_marginal"]
    ):
        lines += ["", "两种评价器都观察到，生成后段分叉的终图更常被判为同类，且 t=8 的同类率高于各自边际基线。这个结果支持本样例中形状类别随反向生成逐渐稳定的解释。"]
    lines += ["", f"反向生成从 t=63 走到 8，逻辑回归的分叉同类率由 {by_time[63]['class_agreement']:.1%} 变到 {by_time[8]['class_agreement']:.1%}，5 近邻由 {by_time[63]['knn']['class_agreement']:.1%} 变到 {by_time[8]['knn']['class_agreement']:.1%}。"
              "机会基线按各自类别边际频率计算。t=0 的更新已无后续随机噪声，相同起点必然产生相同终图，不能计作类别稳定的独立证据。", "",
              "![分叉曲线](06_branching.png)", "![分叉示例](07_branch_examples.png)", "",
              "## 4. 特征方向干预", "",
              "预先固定 h2、t=16，用训练集配对形状的特征均值差构建方形方向，4 次共享配对噪声取平均。正强度沿方形方向，负强度沿圆形方向；干预窗口固定为 t=12–20。方向处于原生激活空间。",
              "方向单位范数乘以训练特征沿该方向的标准差；随机方向使用相同范数。所有强度使用完全相同的初始噪声和后续采样噪声，已核查零干预与基线逐像素一致。", "",
              "| 方向 | 强度 | 逻辑回归方形评分 | 5 近邻方形投票比例 | 逻辑回归相对零强度变化 | 位置变化（像素） | 最近参考图 RMS |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary["interventions"]:
        lines.append(f"| {r['direction']} | {r['strength']:+.1f} | {r['mean_square_probability']:.3f} | {r['knn']['mean_square_probability']:.3f} | {r['mean_probability_delta']:+.3f} | {r['centroid_shift_pixels']:.3f} | {r['nearest_train_reference_rms']:.4f} |")
    lines += ["", f"在 {c['edit_samples']} 个配对采样种子上，计算同一张图在 +3 与 −3 两端的评分差，再减去等范数随机方向的对应差。95% 区间按种子配对重采样 1,000 次。", "",
              "| 评价器 | 候选方向端点差 | 随机方向端点差 | 两个效应之差 [95% 区间] |", "|---|---:|---:|---:|"]
    for key, name in (("logistic", "逻辑回归"), ("knn", "5 近邻")):
        contrast = summary["endpoint_contrasts"][key]
        lo, hi = contrast["paired_ci95"]
        lines.append(f"| {name} | {contrast['semantic_change']:+.3f} | {contrast['random_change']:+.3f} | {contrast['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    if all(v["semantic_change"] < 0 and v["paired_ci95"][1] < 0 for v in summary["endpoint_contrasts"].values()):
        lines += ["", "两种评价器均显示，沿“训练方形减圆形”的方向增加激活，终图的方形评分反而下降，降幅超过这一个等范数随机方向。"
                  "一种待检验的解释是，激活干预改变了网络对形状相关噪声的预测，反向去噪更新减去这部分预测，导致终图变化与激活方向相反。"
                  "本实验没有分解每步噪声预测对终图的贡献，尚不能确定机制。"]
    lines += ["", "![干预曲线](08_intervention.png)", "![固定前四个种子的干预示例](09_edit_examples.png)", "",
              "目标形状评分、非目标位置和参考距离应同时看。该均值差方向只是候选方向；即使效果失败，仍然完成了干预验证流程。本例没有用输出评价器优化方向，避免直接针对评分器做编辑。",
              "一次随机方向、一个种子、一个小模型的结果不能支持正式统计或基础模型结论。", "",
              "## 可复现资料", "",
              "依据 [summary.json](summary.json) 的训练配置，[数据生成器](../shape_data.py) 在内存中按固定种子重建训练、验证、测试图及标签。存档保留[探针结果](probe_metrics.csv)、分叉和干预记录 `branches_t*.npz` 与 `intervention_outputs.npz`。训练时会生成特征 `features.npz` 和权重 `checkpoint.pt`，分发结果时可省略这两个文件。",
              "SVG 为主要曲线和散点图的可编辑矢量版。本实验选择 PCA/t-SNE，暂未加入 UMAP；不报告小样本下的 FID 或推断隐私安全性。",
              "流程通过的条件是：真实训练完成、损失与采样输出有限、划分不混淆、测试探针有实际数值、真实状态能够分叉、零干预能精确回放、图表与原始结果可追溯。语义控制效果是否成立由以上实际结果判断。", ""]
    (destination / "实验结果.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
