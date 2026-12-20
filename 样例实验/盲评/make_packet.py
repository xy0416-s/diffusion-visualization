"""Build or verify a 200-image packet without accessing the archived evaluator labels."""
import argparse
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import secrets
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "results" / "generated.npz"
COUNT, SIDE, SCALE, PER_PAGE = 200, 12, 10, 20
WIDTH, HEIGHT = 160, 164
PUBLIC, PRIVATE = "评阅材料", "仅汇总者"
OPTIONS = ("圆形", "方形", "难判")
GUIDE = """# 圆形与方形盲评

这份材料有 200 张灰度图像。请独立判断每张图整体轮廓更接近圆形还是方形。如果轮廓无法可靠辨认，请记录为“难判”。请勿根据两类应有的比例补足某个类别。

解压后在浏览器中打开表单.html。每个编号可选“圆形”“方形”“难判”，初始均为空。完成后点击“下载记录 CSV”，将文件交给汇总人。页面不会自动保存，关闭前请下载记录。也可使用十张图册 PNG 与空表.csv，按每页从左向右、从上向下的顺序逐张评分。individual/ 存放对应编号的单张灰度图，放大显示时未平滑。请检查 200 个编号均填写一次。“难判”是有效选择，留空表示尚未评阅。

如由两人评分，请分别使用未填的材料，独立作答，彼此不讨论也不查看对方评分。将各自下载的文件分开保存。请在完成前避免查阅项目内对这批图的其他评分。
"""


def csv_blob(rows):
    buf = StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def png_bytes(img, *, compress_level=6):
    buf = BytesIO()
    img.save(buf, "PNG", compress_level=compress_level)
    return buf.getvalue()


def image_u8(arr):
    return np.rint((arr.reshape(SIDE, SIDE).astype(np.float64).clip(-1, 1) + 1)*127.5).astype("uint8")


def html_form(ids):
    opts = '<option value="">请选择</option>' + ''.join(f"<option>{o}</option>" for o in OPTIONS)
    rows = ''.join(f'<label><img src="individual/{i}.png" alt="{i}"><b>{i}</b>'
                   f'<select data-id="{i}" aria-label="{i} 评分类别">{opts}</select></label>\n' for i in ids)
    return ("""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>独立盲评表</title>
<style>body{font:17px system-ui;margin:2rem;max-width:1000px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:18px}label{display:grid;gap:6px;background:#f4f4f4;padding:12px;border-radius:4px}img{width:120px;height:120px;image-rendering:pixelated}button,select{font:inherit}footer{position:sticky;bottom:0;background:white;padding:1rem;border-top:1px solid #aaa}</style>
<h1>灰度图像盲评</h1><p>请逐张选择圆形、方形或难判。轮廓无法可靠辨认时请选择难判。留空表示尚未评分。页面不会自动保存，关闭前请下载记录。</p><main>"""
            +rows+"""</main><footer><output aria-live="polite"></output> <button type="button">下载记录 CSV</button></footer>
<script>
const fields = [...document.querySelectorAll('select')];
const count = () => document.querySelector('output').textContent = '已填写 '+fields.filter(s=>s.value).length+' / '+fields.length;
document.addEventListener('change',count);count();
document.querySelector('button').onclick=()=>{const out=['匿名编号,评分类别',...fields.map(s=>s.dataset.id+','+s.value)].join('\\n')+'\\n';const u=URL.createObjectURL(new Blob(['\\ufeff'+out],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=u;a.download='盲评记录.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
</script></html>""").encode()


def build(source, seed):
    with np.load(source, allow_pickle=False) as data:
        raw = data["images"]  # Keep classifier arrays outside the blinded workflow.
    if raw.shape != (COUNT, SIDE * SIDE) or not np.isfinite(raw).all():
        raise ValueError("Expected 200 finite 12×12 generated images.")
    ids = [f"S{i:03d}" for i in range(1, COUNT + 1)]
    order = np.random.default_rng(seed).permutation(COUNT).tolist()
    font = ImageFont.load_default(size=20)
    files = {"说明.md": GUIDE.encode(), "空表.csv": csv_blob([["匿名编号", "评分类别"]] + [[i, ""] for i in ids]),
             "表单.html": html_form(ids)}
    key = [["匿名编号", "原数组行号_从0开始", "原图像素SHA256"]]
    for page_idx in range(COUNT // PER_PAGE):
        page = Image.new("L", (WIDTH*5, HEIGHT*4), 250)
        draw = ImageDraw.Draw(page)
        for cell in range(PER_PAGE):
            rank = page_idx * PER_PAGE + cell
            i, idx = ids[rank], order[rank]
            src = raw[idx]
            key.append([i, idx, hashlib.sha256(src.tobytes()).hexdigest()])
            display = Image.fromarray(image_u8(src)).resize((SIDE*SCALE,)*2, Image.Resampling.NEAREST)
            x, y = (cell % 5)*WIDTH, (cell // 5)*HEIGHT
            page.paste(display, (x+20, y+8))
            draw.text((x+WIDTH//2, y+135), i, fill=10, font=font, anchor="mt")
            # A fixed canvas with uncompressed IDAT gives every single the same length.
            files[f"individual/{i}.png"] = png_bytes(display, compress_level=0)
        files[f"图册/page_{page_idx+1:02}.png"] = png_bytes(page)
    return files, csv_blob(key)


def zip_packet(files):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, payload in sorted(files.items()):
            zi = ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            zi.compress_type = ZIP_STORED if name.startswith("individual/") else ZIP_DEFLATED
            z.writestr(zi, payload)
    return buf.getvalue()


def verify(root, files, key, source):
    public = root / PUBLIC
    # The distributed archive omits the duplicate, unpacked copy.
    if public.exists() or public.is_symlink():
        present = {p.relative_to(public).as_posix() for p in public.rglob("*") if p.is_file() and p.name != ".DS_Store"}
        if present != set(files):
            raise ValueError("Blinded packet has unexpected or missing files")
        for name, payload in files.items():
            if (public / name).read_bytes() != payload:
                raise ValueError(f"Unexpected packet contents: {name}")
    if (root / PRIVATE / "关联键.csv").read_bytes() != key:
        raise ValueError("Source mapping mismatch")
    with ZipFile(root / "评阅材料.zip") as z:
        if len(z.namelist()) != len(files) or set(z.namelist()) != set(files):
            raise ValueError("Unexpected entries in the rater archive")
        singles = [i for i in z.infolist() if i.filename.startswith("individual/")]
        if (len(singles) != COUNT or len({i.file_size for i in singles}) != 1
                or any(i.compress_type != ZIP_STORED or i.compress_size != i.file_size for i in singles)):
            raise ValueError("All 200 single images must have the same size inside and outside the ZIP")
        for name in files:
            if z.read(name) != files[name]:
                raise ValueError(f"Archive mismatch: {name}")
    with np.load(source) as data:
        images = data["images"]
    records = list(csv.DictReader(StringIO(key.decode("utf-8-sig"))))
    if {int(r["原数组行号_从0开始"]) for r in records} != set(range(COUNT)):
        raise ValueError("Non-bijective source map")
    for n, row in enumerate(records):
        idx = int(row["原数组行号_从0开始"])
        with Image.open(BytesIO(files[f"individual/{row['匿名编号']}.png"])) as single:
            rendered = np.array(single)
        expected = image_u8(images[idx]).repeat(SCALE, axis=0).repeat(SCALE, axis=1)
        np.testing.assert_array_equal(rendered, expected)
        x, y = (n % 5)*WIDTH + 20, ((n % PER_PAGE)//5)*HEIGHT + 8
        with Image.open(BytesIO(files[f"图册/page_{n//PER_PAGE+1:02}.png"])) as page:
            np.testing.assert_array_equal(np.array(page.crop((x, y, x+SIDE*SCALE, y+SIDE*SCALE))), expected)
    print(f"Verified {COUNT} source rows, {COUNT} anonymized images, 10 pages and {len(files)} shareable entries.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    private = args.out / PRIVATE
    seed_path = private / "seed.txt"
    archive = args.out / "评阅材料.zip"
    if seed_path.is_file():
        seed = int(seed_path.read_text(encoding="ascii"))
    elif args.verify or archive.exists() or (private / "关联键.csv").exists():
        p.error("核验原评阅包需要对应的 仅汇总者/seed.txt。生成新包请用 --out 指定空目录。")
    else:
        seed = secrets.randbits(128)
    files, key = build(SOURCE, seed)
    if not args.verify:
        packed = zip_packet(files)
        if archive.exists() and archive.read_bytes() != packed:
            raise FileExistsError("A different packet exists; use --out with a new directory.")
        for name, payload in files.items():
            existing = args.out / PUBLIC / name
            if existing.exists() and existing.read_bytes() != payload:
                raise FileExistsError(f"Existing file differs, use --out with a new directory: {existing}")
        if (private / "关联键.csv").is_file() and (private / "关联键.csv").read_bytes() != key:
            raise FileExistsError("A different source mapping exists; use --out with a new directory.")
        for name, payload in files.items():
            path = args.out / PUBLIC / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        private.mkdir(parents=True, exist_ok=True)
        if not seed_path.exists():
            seed_path.write_text(f"{seed}\n", encoding="ascii")
        (private / "关联键.csv").write_bytes(key)
        archive.write_bytes(packed)
    verify(args.out, files, key, SOURCE)


if __name__ == "__main__":
    main()
