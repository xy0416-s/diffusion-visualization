"""Run the existing main A checks, capture both would-be writes and compare bytes."""
import csv
import io
from pathlib import Path
import sys
from unittest.mock import patch

CIFAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CIFAR))
import verify as legacy

def main():
    seen = set()
    expected = {"paired_bootstrap.csv", "neighbors.csv"}

    def compare(name, rows):
        if name not in expected or name in seen:
            raise ValueError("Unexpected output " + name)
        seen.add(name)
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        if buf.getvalue().encode() != (CIFAR / "results" / name).read_bytes():
            raise ValueError("Archive and recalculation differ for " + name)

    with patch.object(legacy, "save_table", compare):
        legacy.main()
    if seen != expected:
        raise ValueError("Missing tables: " + repr(expected - seen))
    print("Captured both table writes in memory and verified identical CSV bytes.")

if __name__ == "__main__":
    main()
