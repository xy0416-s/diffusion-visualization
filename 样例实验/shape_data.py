"""Recreate the original paired shape splits in memory from a run configuration."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from diffusion import make_shapes


def make_splits(config):
    seed = config.get("data_seed", config["seed"])
    splits = {
        name: make_shapes(config[f"{name}_images"], config["side"], seed + offset)
        for offset, name in enumerate(("train", "validation", "test"))
    }
    seen = set()
    for images, _ in splits.values():
        current = {row.tobytes() for row in images}
        if seen & current:
            raise ValueError("Duplicate image across splits")
        seen.update(current)
    return splits


def load_splits(run: Path):
    return make_splits(json.loads((run / "summary.json").read_text(encoding="utf-8"))["config"])


def split_arrays(splits):
    return {f"{name}_{part}": value for name, pair in splits.items()
            for part, value in zip(("images", "labels"), pair)}


def dataset_sha256(splits):
    """Preserve the original compressed NPZ digest without storing the dataset."""
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, **split_arrays(splits))
        return hashlib.sha256(buffer.getbuffer()).hexdigest()
