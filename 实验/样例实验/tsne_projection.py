"""Rebuild or audit the two h2 projections with in-memory procedural labels."""

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import matplotlib as mpl
from matplotlib import ft2font
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from shape_data import dataset_sha256, load_splits

TIMES = (24, 0)
OUTPUTS = ("tsne_t24.npy", "tsne_t0.npy", "05_tsne.png", "05_tsne.svg")
MANIFEST = "tsne_manifest.json"
PROVENANCE = {"runtime", "script_sha256"}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_projection(run, out, seed, splits=None):
    """Called both from the full experiment and from the archive-only command."""
    if splits is None:
        splits = load_splits(run)
    inputs = {"features.npz": sha256(run / "features.npz"), "generated_splits": dataset_sha256(splits)}
    config = dict(n_components=2, perplexity=30.0, init="pca", learning_rate="auto",
                  method="exact", metric="euclidean",
                  early_exaggeration=12.0, max_iter=750, n_iter_without_progress=300,
                  min_grad_norm=1e-7, n_jobs=1, random_state=seed)
    pca = dict(n_components=25, svd_solver="full", whiten=False)
    labels = splits["test"][1]
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected one binary label per held-out image")
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as temp, threadpool_limits(limits=1), mpl.rc_context():
        stage = Path(temp)
        mpl.rcdefaults()
        mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "shape-tsne-v1"})
        fig = Figure(figsize=(9, 3.8))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        shapes = {}
        with np.load(run / "features.npz", allow_pickle=False) as data:
            for ax, t in zip(axes, TIMES):
                keys = [f"{split}_t{t}_h2" for split in ("train", "test")]
                train, test = (np.ascontiguousarray(data[k], dtype=np.float64) for k in keys)
                if train.ndim != 2 or test.shape != (len(labels), train.shape[1]):
                    raise ValueError(f"Incompatible training/test features at t={t}")
                shapes.update({k: list(x.shape) for k, x in zip(keys, (train, test))})
                scale = StandardScaler().fit(train)
                basis = PCA(**pca).fit(scale.transform(train))
                z = np.ascontiguousarray(basis.transform(scale.transform(test)), dtype=np.float64)
                xy = TSNE(**config).fit_transform(z)
                if not np.isfinite(xy).all():
                    raise ValueError(f"Non-finite projection at t={t}")
                np.save(stage / f"tsne_t{t}.npy", xy, allow_pickle=False)
                for label, (name, color) in enumerate((("Circle", "#287bb5"), ("Square", "#e08231"))):
                    ax.scatter(*xy[labels == label].T, s=10, alpha=0.6, c=color, label=name)
                ax.set(title=f"h2, t={t}", xlabel="t-SNE 1", ylabel="t-SNE 2")
                ax.legend(fontsize=8)
        fig.suptitle("t-SNE: separate fits, illustrative only; coordinates are not comparable", fontsize=11)
        fig.tight_layout()
        fig.savefig(stage / "05_tsne.png", dpi=170)
        fig.savefig(stage / "05_tsne.svg", metadata={"Date": None})
        manifest = {
            "schema_version": 2, "input_sha256": inputs, "feature_shapes": shapes,
            "test_order": "rows of test_t{t}_h2 in features.npz",
            "color_only": "test labels regenerated from the run configuration, in original row order",
            "times": list(TIMES), "input_dtype": "float64", "threadpoolctl_limit": 1,
            "scale": "StandardScaler fit on train, mean and variance scaling",
            "pca_fit": "per-time training features", "pca": pca, "tsne_fit": "held-out rows", "tsne": config,
            "runtime": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine(), "os_release": platform.release(),
                        "numpy_blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
                        "freetype": ft2font.__freetype_version__,
                        **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "matplotlib", "pillow", "threadpoolctl")}},
            "script_sha256": sha256(Path(__file__)),
            "output_sha256": {name: sha256(stage / name) for name in OUTPUTS},
        }
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in (*OUTPUTS, MANIFEST):
            (stage / name).replace(out / name)


def verify(run, seed):
    expected = json.loads((run / MANIFEST).read_text(encoding="utf-8"))
    # Check the published artifacts themselves, then regenerate in isolation.
    for name in OUTPUTS:
        if sha256(run / name) != expected["output_sha256"][name]:
            raise ValueError(f"Archived output SHA-256 differs: {name}")
    if sha256(run / "features.npz") != expected["input_sha256"]["features.npz"]:
        raise ValueError("Archived input SHA-256 differs: features.npz")
    splits = load_splits(run)
    if dataset_sha256(splits) != expected["input_sha256"]["generated_splits"]:
        raise ValueError("Reconstructed dataset SHA-256 differs")
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        write_projection(run, dest, seed, splits)
        actual = json.loads((dest / MANIFEST).read_text(encoding="utf-8"))
        changed = {k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}
        if changed - PROVENANCE:
            raise ValueError("Rebuilt manifest differs in " + ", ".join(sorted(changed - PROVENANCE)))
        if drift := changed & PROVENANCE:
            print("Provenance differs in " + ", ".join(sorted(drift)) +
                  ". Inputs, settings and rebuilt outputs match.", file=sys.stderr)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="Run folder containing features.npz and summary.json")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="Verify the published files and rebuild without modifying them")
    mode.add_argument("--out", type=Path, help="Write a fresh projection into an empty output folder")
    args = cli.parse_args()
    seed = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))["config"]["seed"]
    if args.verify:
        verify(args.run, seed)
        print(f"Verified inputs, configuration, coordinates, PNG and SVG for {args.run}.")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            cli.error("--out must be an empty or new directory")
        write_projection(args.run, args.out, seed)
        print(f"Wrote projections and {MANIFEST} to {args.out}.")


if __name__ == "__main__":
    main()
