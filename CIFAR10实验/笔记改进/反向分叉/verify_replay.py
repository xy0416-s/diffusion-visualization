"""Compare two separately generated archives and normalized scheduler metadata."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(folder):
    m = json.loads((folder / "sampling.json").read_text())
    # diffusers emits this bookkeeping list from an unordered set. No timestep,
    # coefficient or seed is normalized here.
    config = m["scheduler"]
    config["_use_default_values"] = sorted(config.get("_use_default_values", []))
    return m


def verify(a, b):
    if a.resolve() == b.resolve():
        raise ValueError("Supply two distinct archived runs")
    for name in ("paths.npz", "roots_t140.npz"):
        if sha(a / name) != sha(b / name):
            raise ValueError(f"Two runs disagree byte-for-byte: {name}")
    if normalized(a) != normalized(b):
        raise ValueError("Sampler metadata differs")
    print("Two sampling runs matched byte-for-byte in all arrays; scheduler settings matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("other_run", type=Path)
    parser.add_argument("--reference", type=Path, default=HERE)
    args = parser.parse_args()
    verify(args.reference, args.other_run)
