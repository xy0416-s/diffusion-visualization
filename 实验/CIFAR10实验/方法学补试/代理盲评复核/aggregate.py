"""Aggregate blinded AI labels only. The original human rating files stay untouched."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PACK = HERE.parent / "人工盲评"
PROJECT = HERE.parents[2]
TOY = PROJECT / "样例实验"
sys.path.insert(0, str(PACK))
from score_ratings import parse_sheet, summarize, VALUE


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cifar(mode):
    private = PACK / "仅汇总者"
    manifest = json.loads((private / "packet_manifest.json").read_text())
    if sha(private / "key.csv") != manifest["hash_by_output"]["仅汇总者/key.csv"] or sha(private/"protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("Wrong archive key or protocol")
    plan = json.loads((private / "protocol.json").read_text())
    key = rows(private / "key.csv")
    files = ([HERE/"cifar_AI_V1.csv", HERE/"cifar_AI_V2.csv"] if mode=="single_png"
             else [HERE/"cifar_AI_A.csv", HERE/"cifar_AI_B.csv"])
    sheets, who = {}, []
    for wave, file in zip("AB", files, strict=True):
        sheet, person = parse_sheet(file.read_bytes(), [k[wave] for k in key])
        if not person or not person.startswith("ai-"):
            raise ValueError("Expected an explicit AI rater ID")
        if len(sheet) != 96 or not all(sheet.values()):
            raise ValueError("Incomplete AI sheet")
        who.append(person)
        sheets[wave] = sheet
    counts = summarize(key, sheets, who, plan)
    counts["status"] = "AI visual ratings only"
    counts["rating_sha256"] = {f.name:sha(f) for f in files}
    roots = {}
    for k in key:
        rid = int(k["root"])
        group = roots.setdefault(rid, {})
        condition = (int(k["direction"]), int(k["sign"]))
        if condition in group:
            raise ValueError("Duplicate endpoint")
        group[condition] = tuple(sheets[w][k[w]] for w in "AB")
        group["stratum"] = int(k["stratum"])
    per_root = []
    for rid, g in sorted(roots.items()):
        complete = all(label in VALUE for d in (0,1) for s in (-1,1) for label in g[d,s])
        diffs = [sum(VALUE[g[d,1][r]] - VALUE[g[d,-1][r]] for r in (0,1))/2
                 for d in (0,1)] if complete else (None,None)
        per_root.append(dict(root=rid,stratum=g["stratum"],complete=complete,
                             candidate_endpoint_delta=diffs[0],random871_endpoint_delta=diffs[1],
                             contrast=(diffs[0]-diffs[1]) if complete else None))
    if len(per_root) != 24:
        raise ValueError("Unexpected root count")
    ok = [r for r in per_root if r["complete"]]
    groups = [[r["contrast"] for r in ok if r["stratum"]==s] for s in (0,1)]
    if all(groups):
        np.testing.assert_allclose(counts["primary_estimate"], np.mean([np.mean(g) for g in groups]))
    counts["per_root"] = per_root
    return counts


def toy():
    key = rows(TOY / "盲评/仅汇总者/关联键.csv")
    idx = {r["匿名编号"]:int(r["原数组行号_从0开始"]) for r in key}
    ids = sorted(idx)
    if len(key)!=len(idx) or sorted(idx.values())!=list(range(200)):
        raise ValueError("Unexpected toy key")
    files=[HERE/("toy_AI_"+w+".csv") for w in "AB"]
    opts=["圆形","方形","难判"]
    ratings=[]
    for p in files:
        raw=rows(p)
        data={r["匿名编号"]:r["评分类别"] for r in raw}
        if len(raw)!=200 or sorted(data)!=ids or set(data.values())-set(opts):
            raise ValueError("Invalid toy rating table")
        ratings.append(np.array([opts.index(data[i]) for i in ids]))
    a,b=ratings
    table=np.zeros((3,3),int)
    np.add.at(table,(a,b),1)
    chance=np.dot(table.sum(0),table.sum(1))/len(a)**2
    agreement=np.trace(table)/len(a)
    both_determinate=(a<2)&(b<2)
    joint=both_determinate & (a==b)
    model={}
    with np.load(TOY/"results/generated.npz") as f:
        for method in ("predicted_labels","knn_labels"):
            pred=f[method][[idx[i] for i in ids]]
            model[method]=dict(on_common_decidable_n=int(both_determinate.sum()),
                               matches_A=int((pred[both_determinate]==a[both_determinate]).sum()),
                               matches_B=int((pred[both_determinate]==b[both_determinate]).sum()),
                               on_unanimous_decidable_n=int(joint.sum()),
                               matches_unanimous=int((pred[joint]==a[joint]).sum()))
    return dict(n_images=200,labels=opts,ratings_A_by_B=table.tolist(),
                agreement=float(agreement),kappa=float((agreement-chance)/(1-chance)) if chance<1 else None,
                shared_decidable_n=int(both_determinate.sum()),shared_decidable_and_agree_n=int(joint.sum()),
                model_agreement_descriptive=model,rating_sha256={p.name:sha(p) for p in files})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    results=dict(source="paired, blinded visual judgments by AI subagents, no human responses",
                 human_responses=0,ai_family="same model family; no claim of independent human or algorithmic replication",
                 cifar_single=cifar("single_png"),cifar_grid_sensitivity=cifar("grid"),toy_grid=toy(),
                 interpretation="Binary category flips and signed deltas are not equivalent. Complete-case bootstrap conditions on the retained roots; a degenerate interval cannot establish equivalence. Full-root missingness bounds are not confidence intervals.")
    p=HERE/"results.json"
    encoded = json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.verify:
        if p.read_text() != encoded:
            raise ValueError("Results differ from locked AI rating CSVs")
    else:
        p.write_text(encoded)
    for mode in ("cifar_single","cifar_grid_sensitivity"):
        print(mode,{k:v for k,v in results[mode].items() if k not in ("per_root","rating_sha256")})
    print(results["toy_grid"])


if __name__=="__main__":
    main()
