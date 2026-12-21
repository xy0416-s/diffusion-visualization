"""Render the archived figures with NumPy and Matplotlib. No training or downloads."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

if __package__:
    from . import build_projection as projection, build_results as results
else:
    import build_projection as projection
    import build_results as results


HERE = Path(__file__).resolve().parent
FIGURES = {
    "umap": ("01_类别特征的共享投影", projection.shared_umap),
    "readout": ("02_类别读出", results.readout),
    "branching": ("03_反向分叉", results.branching),
    "intervention": ("04_类别干预", results.intervention),
    "pca": ("05_共享PCA", projection.shared_pca),
    "compare": ("06_独立投影对比", projection.compare),
    "heatmap": ("07_读出准确率热图", results.heatmap),
}


def configure_style(font_file=None):
    if font_file:
        font_manager.fontManager.addfont(font_file)
        font = font_manager.FontProperties(fname=font_file).get_name()
    else:
        candidates = ("Hiragino Sans GB", "PingFang SC", "Microsoft YaHei", "SimHei",
                      "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
                      "Noto Sans CJK JP", "Songti SC", "Heiti TC")
        available = font_manager.get_font_names()
        font = next((name for name in candidates if name in available), None)
        if not font:
            raise SystemExit("未找到中文字体。请安装 Noto Sans CJK SC 或用 --font 指定中文字体文件。")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 10,
        "text.color": "#182A38", "axes.labelcolor": "#445E70",
        "xtick.color": "#445E70", "ytick.color": "#445E70",
        "axes.unicode_minus": False, "legend.frameon": False,
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "svg.hashsalt": "cifar-figures",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", nargs="+", choices=FIGURES, default=list(FIGURES),
                        help="选择一张或多张图，默认绘制全部")
    parser.add_argument("--format", nargs="+", choices=("png", "svg", "pdf"), default=["png"])
    parser.add_argument("--out", type=Path, default=HERE / "输出", help="输出文件夹")
    parser.add_argument("--font", type=Path, help="中文字体文件路径（TTF、OTF 或 TTC）")
    args = parser.parse_args()
    configure_style(args.font)
    out = args.out.expanduser().resolve()
    if out in (HERE / "示例", HERE.parent / "对外材料/展示图", HERE.parent / "演示/配图"):
        parser.error("请选择单独的输出目录，以免覆盖已发布的图片。")
    out.mkdir(parents=True, exist_ok=True)
    # Finish each export before replacing an earlier rendering. Never follow a file link.
    with TemporaryDirectory(dir=out) as stage:
        for name in args.figure:
            stem, make = FIGURES[name]
            fig = make()
            try:
                for fmt in args.format:
                    path = out / f"{stem}.{fmt}"
                    if path.is_symlink():
                        parser.error(f"输出文件已是符号链接，未覆盖 {path}")
                    draft = Path(stage) / path.name
                    fig.savefig(draft, dpi=180 if fmt == "png" else 360)
                    draft.replace(path)
                    print(path)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    main()
