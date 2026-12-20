"""Prepare two independently anonymized packets for human ratings of the same images."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "仅汇总者"
SOURCE = HERE.parent / "干预独立重复"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def png_bytes(tensor):
    pixels = np.rint((tensor.astype(np.float64) + 1) * 127.5).clip(0, 255).astype(np.uint8)
    pixels = np.moveaxis(pixels, 0, -1).repeat(4, axis=0).repeat(4, axis=1)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG", compress_level=0)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        np.testing.assert_array_equal(im, pixels)
        if im.info:
            raise ValueError("Unexpected PNG metadata")
    return data


GUIDE = """请独立评阅，不查看另一位评阅者的表格或模型结果。
每位评阅者只打开自己的包。将全部文件解压，按编号查看 图片 文件夹中的单图，在 评分.csv 中填写相同的个人代号和每张图的判断。
四项可选值为 飞机、船、其他、无法判断。图中有可辨认对象、但主要对象既非飞机也非船，选“其他”。无法辨认主要对象、画面含混或在选项之间不能决定，选“无法判断”。未查看请留空。
请保留全部编号与表头。可以使用不含真实姓名的代号；两位评阅者应使用各自不同的代号。交回时仅需提供自己的 CSV。
"""


def packet(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, data)
    return buf.getvalue()


def build():
    p = json.loads((PRIVATE / "protocol.json").read_text())
    locked = json.loads((SOURCE / "selection_lock.json").read_text())
    archive = SOURCE / "trajectories.npz"
    with archive.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    if fingerprint != json.loads((SOURCE / "run.json").read_text())["archive_sha256"]:
        raise ValueError("Trajectory fingerprint differs")
    rng = np.random.default_rng(p["sampling_seed"])
    with np.load(archive) as z:
        selected, union, edited = z["selected"], z["union"], z["edited"]
        np.testing.assert_array_equal(locked["selected"], selected)
        np.testing.assert_equal(selected.shape, (2*p["stratum_size"],))
        np.testing.assert_equal(len(np.unique(selected)), len(selected))
        np.testing.assert_equal(union, np.unique(union))
        np.testing.assert_equal(edited.shape, (4, 2, len(union), 3, 32, 32))
        sample = np.stack([np.sort(rng.choice(np.sort(group), size=p["n_per_stratum"], replace=False))
                           for group in np.split(selected, 2)])
        if not np.isin(sample, union).all():
            raise ValueError("Missing root from endpoint archive")
        lookup = [(h, int(root), d, sign) for h, group in enumerate(sample) for root in group
                  for d in p["directions"] for sign in p["signs"]]
        images = [png_bytes(edited[d, (s + 1)//2, np.searchsorted(union, r)]) for _, r, d, s in lookup]
    if len({len(raw) for raw in images}) != 1:
        raise ValueError("Image sizes could expose conditions")
    files = {}
    maps = [dict(stratum=h, root=r, direction=d, sign=s) for h, r, d, s in lookup]
    fields = ["匿名编号", "评阅者代号", "评分"]
    for wave, seed in zip("AB", p["packet_rng"], strict=True):
        zipfiles = {"填写说明.txt": GUIDE.encode()}
        rows = []
        order = np.random.default_rng(seed).permutation(len(lookup))
        for i, original in enumerate(order):
            alias = f"{wave}{i+1:03}"
            maps[original][wave] = alias
            rows.append(dict(zip(fields, [alias, "", ""], strict=True)))
            zipfiles[f"图片/{alias}.png"] = images[original]
        zipfiles["评分.csv"] = csv_bytes(rows, fields)
        files[HERE / f"评阅{wave}.zip"] = packet(zipfiles)
    files[PRIVATE / "key.csv"] = csv_bytes(maps, ["stratum", "root", "direction", "sign", "A", "B"])
    manifest = dict(source_archive_sha256=fingerprint, protocol_sha256=sha((PRIVATE/"protocol.json").read_bytes()),
                    hash_by_output={str(path.relative_to(HERE)):sha(data) for path,data in files.items()},
                    roots=len(sample.flat), images_per_reviewer=len(images), unique_png_lengths=[len(images[0])],
                    sample_disclosure="share evaluator ZIP only; seed and key are private", submitted_ratings_at_packaging=0)
    files[PRIVATE / "packet_manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Artifact mismatch: {path.name}")
        else:
            path.write_bytes(data)
    print("Verified" if args.verify else "Generated", "two 96-image packets, with no submitted human ratings.")


if __name__ == "__main__":
    main()
