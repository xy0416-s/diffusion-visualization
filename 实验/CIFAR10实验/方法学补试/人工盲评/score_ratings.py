"""Read returned human score sheets; without submissions show the empty state."""
import argparse
import csv
import io
import json
import unicodedata
import zipfile
from pathlib import Path

import numpy as np

from blind import HERE, PRIVATE

CATEGORIES = ("飞机", "船", "其他", "无法判断")
VALUE = {"飞机": -1, "船": 1, "其他": 0}
FIELDS = ["匿名编号", "评阅者代号", "评分"]


def parse_sheet(data, expected):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if reader.fieldnames != FIELDS:
        raise ValueError("Unexpected columns")
    out, persons = {}, set()
    for row in reader:
        if set(row) != set(FIELDS) or any(v is None for v in row.values()):
            raise ValueError("Malformed rating row")
        alias, person, label = (row[k].strip() for k in FIELDS)
        if alias not in expected or alias in out:
            raise ValueError("Unknown or duplicate anonymous ID")
        if label and (not person or label not in CATEGORIES):
            raise ValueError("Each rating needs a reviewer code and a valid category")
        if person:
            persons.add(unicodedata.normalize("NFKC", person).strip().casefold())
        out[alias] = label
    if set(out) != set(expected) or len(persons) > 1:
        raise ValueError("Sheet must retain all IDs and use at most one reviewer code")
    return out, next(iter(persons), None)


def agreement(paired):
    table = np.zeros((4, 4), dtype=int)
    for first, second in paired:
        if first and second:
            table[CATEGORIES.index(first), CATEGORIES.index(second)] += 1
    n = table.sum()
    if n:
        observed = np.trace(table) / n
        chance = table.sum(1) @ table.sum(0) / n**2
        kappa = (observed - chance)/(1 - chance) if chance < 1 else None
    else:
        observed = kappa = None
    return dict(n=int(n), agreement=observed, kappa=kappa, labels=CATEGORIES,
                confusion_a_rows_b_columns=table.tolist())


def summarize(key, sheets, people, protocol):
    if people[0] and people[0] == people[1]:
        raise ValueError("Independent ratings require distinct reviewer codes")
    score = np.array([[sheets[w][r[w]] for w in "AB"] for r in key])
    n = (score != "").sum(0)
    result = dict(status="waiting_for_human_ratings", submitted_by_sheet=n.tolist(),
                  pending_by_sheet=(len(key) - n).tolist(),
                  unclear_by_sheet=(score == "无法判断").sum(0).tolist(),
                  observed_agreement=agreement(score), primary_estimate=None, primary_ci95=None,
                  all_root_missingness_bounds=None)
    if n.sum() == 0:
        return result
    raw = {}
    for row, labels in zip(key, score, strict=True):
        ident = (int(row["stratum"]), int(row["root"]))
        factor = int(row["sign"]) * (1 if int(row["direction"]) == 0 else -1)
        vals = np.array([VALUE.get(lab, np.nan) for lab in labels])
        raw.setdefault(ident, []).append(factor * vals)
    complete = [[], []]
    limits = [[], []]
    for (h, _r), endpoints in raw.items():
        items = np.stack(endpoints)
        if items.shape != (4, 2):
            raise ValueError("Need four matched endpoints and two raters")
        if np.isfinite(items).all():
            complete[h].append(float(items.sum()/2))
        limits[h].append([np.where(np.isfinite(items), items, bound).sum()/2 for bound in (-1, 1)])
    result.update(status="complete" if (n == len(key)).all() else "partial_ratings",
                  complete_roots_by_stratum=list(map(len, complete)),
                  all_root_missingness_bounds=np.mean([np.mean(h, axis=0) for h in limits], axis=0).tolist())
    if all(complete):
        result["primary_estimate"] = float(np.mean([np.mean(group) for group in complete]))
    if min(map(len, complete)) >= 2:
        rng = np.random.default_rng(protocol["boot_seed"])
        means = [rng.choice(group, (protocol["boot_reps"], len(group)), replace=True).mean(1) for group in complete]
        result["primary_ci95"] = np.quantile((means[0]+means[1])/2, [.025,.975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for wave in ("a", "b"):
        parser.add_argument(f"--{wave}", type=Path)
    args = parser.parse_args()
    protocol = json.loads((PRIVATE / "protocol.json").read_text())
    text = (PRIVATE / "key.csv").read_bytes()
    import hashlib
    meta = json.loads((PRIVATE/"packet_manifest.json").read_text())
    if hashlib.sha256(text).hexdigest() != meta["hash_by_output"]["仅汇总者/key.csv"]:
        raise ValueError("Decoding key differs from published packet manifest")
    if hashlib.sha256((PRIVATE/"protocol.json").read_bytes()).hexdigest() != meta["protocol_sha256"]:
        raise ValueError("Scoring protocol differs from published packet")
    key = list(csv.DictReader(io.StringIO(text.decode("utf-8-sig"))))
    sheets, people = {}, []
    for wave, path in zip("AB", (args.a, args.b)):
        if path:
            data = path.read_bytes()
        else:
            with zipfile.ZipFile(HERE / f"评阅{wave}.zip") as z:
                data = z.read("评分.csv")
        sheet, person = parse_sheet(data, [r[wave] for r in key])
        sheets[wave] = sheet
        people.append(person)
    print(json.dumps(summarize(key, sheets, people, protocol), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
