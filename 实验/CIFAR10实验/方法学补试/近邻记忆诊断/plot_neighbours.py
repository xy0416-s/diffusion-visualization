"""Display fixed order statistics and the unique jointly close late branch pair."""
import argparse
import csv
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nearest import HERE, SRC, dataset, pixels


FONT_CANDIDATES = (
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
)
PNG = HERE / "生成图与最近训练图.png"
SIDE = 96
X_QUERY, X_TRAIN = 355, 545
NAVY, GRAY, BASE, LINE = "#182a38", "#40586a", "#f7f9fa", "#d2dbe0"


def glyph(size):
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise RuntimeError("A Chinese font is needed to render labels; add one to FONT_CANDIDATES.")


def row_data():
    with (HERE / "nearest_per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    m = json.loads((HERE / "metrics.json").read_text())
    cutoff = m["cutoff_raw_squared_distance"]
    roots = sorted((r for r in rows if r["group"] == "small50"),
                   key=lambda r: (int(r["train50k_sse"]), int(r["root_seed"])))
    if len(roots) != 64:
        raise ValueError("Expected 64 unselected fixed_small roots")
    chosen = [(label, roots[idx]) for idx, label in ((0,"距离最小 · 第 1 名"),
                (31,"下中位秩 · 第 32 名"), (63,"距离最大 · 第 64 名"))]
    grouped = defaultdict(list)
    for row in rows:
        if row["group"] == "branch_60":
            grouped[row["root_seed"]].append(row)
    pairs = [(a, b) for run in grouped.values() for a, b in combinations(
        sorted(run, key=lambda r: int(r["branch"])), 2)
        if a["train50k_nn"] == b["train50k_nn"] and
        max(int(a["train50k_sse"]), int(b["train50k_sse"])) <= cutoff]
    if len(pairs) != 1 or len(grouped) != 64:
        raise ValueError("Expected exactly one jointly close pair over 64 roots")
    for n, item in enumerate(pairs[0]):
        chosen.append((f"同根配对 · 端点 {n+1}",item))
    return chosen, m["cutoff_rgb_rms"]


def load():
    chosen, cutoff = row_data()
    train = dataset()[0]
    with np.load(SRC / "small50.npz") as f:
        keys = f["root_seed"]
        generated = pixels(f["final"])
    with np.load(SRC / "branches.npz") as f:
        np.testing.assert_array_equal(f["roots"], np.arange(len(keys)))
        tindex, = np.flatnonzero(f["times"] == 60)
        branched = pixels(f["final"][tindex])
    tiles = []
    for label, r in chosen:
        i, = np.flatnonzero(keys == int(r["root_seed"]))
        j = int(r["train50k_nn"])
        q = generated[i] if r["group"] == "small50" else branched[i, int(r["branch"])]
        ref = train[j].reshape(3,32,32)
        sse = np.square(q.astype("i4") - ref.astype("i4")).sum(dtype="i8")
        expected = np.sqrt(sse / 3072)/255
        if sse != int(r["train50k_sse"]) or abs(float(r["train50k_rms"]) - expected) > 1e-12:
            raise ValueError("Source pixels and distance do not agree")
        tiles.append((label, r, np.moveaxis(q, 0, -1), np.moveaxis(ref, 0, -1)))
    return tiles, cutoff


def layout():
    im = Image.new("RGB",(1010,855),"#ffffff")
    d = ImageDraw.Draw(im)
    f14, f17, f20, f25, f32 = map(glyph, (14,17,20,25,32))
    tiles, cutoff = load()
    d.text((36,22),"生成图与最近训练图",font=f32,fill=NAVY)
    d.text((37,70),"CIFAR-10  ·  对 50,000 张官方训练图逐一检索  ·  对齐 RGB 像素均方根距离",font=f17,fill=GRAY)
    d.text((37,103),f"独立校准图的下 1% 距离阈值为 {cutoff:.5f}。图像从 32 × 32 整数倍放大，保留原始像素。",font=f17,fill=GRAY)
    for x, title in ((38,"选图规则"),(X_QUERY,"生成终图"),(X_TRAIN,"最近训练图"),(730,"检索结果")):
        d.text((x,146),title,font=f20,fill=NAVY)
    checked = []
    for k, (label,r,q,ref) in enumerate(tiles):
        top = 181 + 120*k + (31 if k>=3 else 0)
        if k == 3:
            d.text((38,top-28),"晚期分叉 t = 60，两端共享同一近邻且均落入阈值的唯一一对（共 384 个分支对）。",
                   font=f17,fill="#075e58")
        d.rectangle((24,top,985,top+116), fill=BASE if k%2 == 0 else "#ffffff")
        d.line((24,top,985,top),fill=LINE,width=1)
        d.text((38,top+10),label,font=f20,fill=NAVY)
        d.text((38,top+45),f"根种子  {r['root_seed']}",font=f17,fill=GRAY)
        group = "未分叉 · 50 步 fixed_small" if k<3 else f"分支编号  {r['branch']}（从 0 编号）"
        d.text((38,top+73),group,font=f14,fill=GRAY)
        for x, a in ((X_QUERY,q),(X_TRAIN,ref)):
            patch = Image.fromarray(a).resize((SIDE,SIDE),Image.Resampling.NEAREST)
            im.paste(patch,(x,top+10))
            checked.append(((x,top+10), a))
        d.text((730,top+13),f"距离  {float(r['train50k_rms']):.5f}",font=f20,fill=NAVY)
        d.text((730,top+45),f"训练图编号  {r['train50k_nn']}",font=f17,fill=GRAY)
        d.text((730,top+74),"达到接近阈值" if r["within_cutoff"]=="1" else "高于接近阈值",
               font=f17,fill="#075e58" if r["within_cutoff"]=="1" else GRAY)
    d.text((37,826),"上三行按 64 张未分叉终图的距离排序。距离只衡量对齐像素的接近程度。训练图编号从 0 开始。",
           font=f14,fill=GRAY)
    return im, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    im, checked = layout()
    if not args.verify:
        im.save(PNG)
    with Image.open(PNG) as saved:
        np.testing.assert_array_equal(np.asarray(saved), np.asarray(im))
        for (x,y), a in checked:
            tile = np.asarray(saved.crop((x,y,x+SIDE,y+SIDE)))
            np.testing.assert_array_equal(tile,np.repeat(np.repeat(a,3,axis=0),3,axis=1))
    print(f"Checked 10 RGB tiles against source pixels in {PNG.name} ({im.width}x{im.height}).")


if __name__ == "__main__":
    main()
