"""Display original unselected roots 0..3 at the prespecified unit dose; verify source pixels."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/"采样器复核"/"生成干预"/"outputs.npz"
PNG = HERE/"同轨迹干预示例.png"
IDS = (0, 1, 2, 3)
SIDE = 96
X = (130, 276, 442, 608, 754)
Y = (174, 309, 444, 579)
FONTS = ("/System/Library/Fonts/STHeiti Light.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "C:/Windows/Fonts/msyh.ttc")


def load():
    with np.load(HERE/"control_original.npz") as new, np.load(SOURCE) as old:
        np.testing.assert_array_equal(old["roots"], new["root_ids"])
        np.testing.assert_array_equal(old["signs"], [-1, 1])
        np.testing.assert_array_equal(new["signs"], [-1, 1])
        np.testing.assert_array_equal(new["baseline"], old["baseline"])
        idx, = np.nonzero(new["doses"] == 1)
        jdx, = np.nonzero(old["doses"] == 1)
        if len(idx) != 1 or len(jdx) != 1 or list(old["roots"][:4]) != list(IDS):
            raise ValueError("Need the four original roots and exactly one unit dose")
        candidate = old["images"][0, jdx.item(), :, :4]
        brightness = new["images"][idx.item(), :, :4]
        base = new["baseline"][:4]
        return np.stack((candidate[0], candidate[1], base, brightness[0], brightness[1]), axis=1)


def tile(x):
    return np.rint(np.clip((x.transpose(1,2,0).astype("float64")+1)/2,0,1)*255).astype("uint8")


def plot(data):
    font = next((p for p in FONTS if Path(p).exists()),None)
    if font is None:
        raise RuntimeError("Install a CJK font or set FONTS in this script")
    def f(size):
        return ImageFont.truetype(font, size)
    fig = Image.new("RGB",(881,741),"#f8f8f4")
    d = ImageDraw.Draw(fig)
    ink, muted = "#1d3242", "#4d6067"
    d.text((27,16),"同一条轨迹，不同的干预方向",fill=ink,font=f(33))
    d.text((29,66),"原未筛选组前四条轨迹   ·   固定一倍剂量   ·   每行使用相同的后续噪声",fill=muted,font=f(17))
    for col, title in enumerate(("类别方向 −","类别方向 +","未干预","亮度方向 −","亮度方向 +")):
        d.text((X[col]+SIDE//2,130),title,anchor="ma",fill=ink,font=f(16))
    for i, row in enumerate(data):
        d.text((25,Y[i]+39),f"轨迹 {IDS[i]:02d}",fill=ink,font=f(19))
        for j, arr in enumerate(row):
            pic = Image.fromarray(tile(arr)).resize((SIDE,SIDE), resample=Image.Resampling.NEAREST)
            fig.paste(pic,(X[j],Y[i]))
            y = ((arr.astype("float64").mean((1,2))+1)/2) @ [.2126,.7152,.0722]
            d.text((X[j]+SIDE//2,Y[i]+99),f"Y = {y:.3f}",fill=muted,font=f(13),anchor="ma")
    d.text((27,705),"Y 是终图的平均亮度（0–1）。正负号表示施加激活的符号。",fill=muted,font=f(15))
    fig.save(PNG)


def check(data):
    with Image.open(PNG) as f:
        if f.size != (881,741):
            raise ValueError("Wrong canvas size")
        for i, row in enumerate(data):
            for j, arr in enumerate(row):
                actual=np.asarray(f.crop((X[j],Y[i],X[j]+SIDE,Y[i]+SIDE)))
                np.testing.assert_array_equal(actual,np.repeat(np.repeat(tile(arr),3,axis=0),3,axis=1))
    print("Verified all 20 tiles against paired final images.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    data=load()
    if not args.verify:
        plot(data)
    check(data)
