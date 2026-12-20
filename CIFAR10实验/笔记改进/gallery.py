"""Collect the released figures, preserving their original aspect ratios."""
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

HERE = Path(__file__).resolve().parent
PAGES = [
    ("跨时间步读出", "跨步复核/holdout_margin.png", "新增 2,000 张独立测试图。观察固定分类器的类别分差，并与各类召回率变化对照。"),
    ("猫图的改判样例", "跨步复核/cat_examples.png", "按预定编号规则取图，便于提出假设。背景或姿态的作用仍需单独验证。"),
    ("共享 PCA", "共享坐标/共享PCA.png", "同一套训练集坐标对应五个时间步，使用相同测试图及作图范围。"),
    ("共享 UMAP", "共享坐标/共享UMAP.png", "原始与均值对齐的特征使用同一映射。二维位置的变化须结合原生近邻解释。"),
    ("同图位移与近邻", "共享坐标/位移与近邻.png", "把上采样层的同图差异分解为共同漂移与逐图残差，并检查同一批图之间的近邻集合。"),
    ("空间响应与遮挡", "空间遮挡/空间遮挡.png", "400 张图、6,400 个等面积对照。物体部件没有独立位置标注。"),
    ("相同观测下的接收器", "同码接收/同码接收.png", "512 bit 名义净载荷。恢复误差、分类效用及隐私是不同的问题。"),
    ("采样方差与终图纹理", "../采样器复核/分叉与采样/采样器对照.png", "64 个相同起点，对照两种 50 步方差和原生 1,000 步。生成图没有人工类别真值。"),
    ("修正采样器后的真实反向分叉", "../采样器复核/分叉与采样/修正分叉.png", "64 条根轨迹、四个分叉时刻，使用实际预测类别频率估计机会率。"),
    ("提前干预与剂量扫描", "../采样器复核/生成干预/剂量扫描.png", "t=480 至 200，比较船减飞机方向与三条等范数随机方向。预设主剂量为一倍。"),
    ("同一根的干预终图", "../采样器复核/生成干预/配对终图.png", "正负端点共享状态和后续噪声。类别转换与像素变化分别检验。"),
    ("目标评分较高轨迹中的干预", "../采样器复核/目标富集/富集配对终图.png", "旧 CNN 用未编辑图筛根，独立 ResNet-56 给终图分类。结论限于该条件。"),
]


def main():
    plt.rcParams.update({"font.family": ["Arial", "Hiragino Sans GB", "DejaVu Sans"], "pdf.fonttype": 42})
    stamp = datetime(2026, 12, 8, tzinfo=timezone.utc)
    path = HERE / "CIFAR10_实验改进图集.pdf"
    with PdfPages(path, metadata={"Title": "CIFAR-10 潜在语义实验 · 补充图集", "CreationDate": stamp}) as pdf:
        for i, (title, fn, caption) in enumerate(PAGES, 1):
            with Image.open(HERE / fn) as source:
                fig = plt.figure(figsize=(13, 8), facecolor="white")
                fig.text(.042,.946,title, fontsize=17,weight="bold",color="#183147")
                fig.text(.955,.948,f"CIFAR-10    {i:02d} / {len(PAGES):02d}",ha="right",fontsize=10,color="#176d68")
                ax = fig.add_axes([.035,.11,.93,.79])
                ax.imshow(source, interpolation="antialiased")
                ax.axis("off")
                fig.text(.042,.045,caption,fontsize=10,color="#425c68")
                pdf.savefig(fig, dpi=185)
                plt.close(fig)
    print(f"Published {len(PAGES)} figure pages to {path}")


if __name__ == "__main__":
    main()
