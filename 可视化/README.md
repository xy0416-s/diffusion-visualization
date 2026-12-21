# 从扩散特征到实验图

[项目首页](../README.md) · [实验结果索引](../CIFAR10实验/README.md) · [逐步复算 Notebook](../演示/实验讲解.ipynb) · [二维与三维交互图](../report/类别特征投影_交互版.html)

画图前先选要比较的对象。想看同一批图在不同噪声下如何分布，用共享坐标。想看每组特征各自的局部结构，让每组独立降维。判断类别信号是否可靠，再回到逐图预测、近邻统计和配对区间。

## 从结果文件重画七张图

从仓库根目录运行，使用 Python 3.9 或以上版本。两个依赖装好后即可离线画图。命令读取存档坐标与数表，不下载图片、训练模型或重新拟合降维。

```bash
python3 -m pip install -r 可视化/requirements.txt
python3 可视化/draw.py
```

默认把七张 PNG 保存到 `可视化/输出/`。该目录已被 Git 忽略。想单独比较几种投影，或为论文准备矢量图，可以同时指定多个图名和格式。

```bash
python3 可视化/draw.py --figure pca umap compare --format png svg pdf --out 可视化/输出/降维
python3 可视化/draw.py --figure heatmap branching intervention --format pdf
```

图中文字需要中文字体。脚本会查找系统字体，也可以在命令末尾加 `--font "/路径/中文字体.ttf"`。同名重绘文件会更新，请将 `--out` 指向独立的输出目录。

| 图名与预览 | 适合回答的问题 | 数据与绘图函数 |
|---|---|---|
| [`pca` 共享 PCA](示例/05_共享PCA.png) | 两个时间步在同一组线性主轴上偏移多少？ | [共享坐标](../CIFAR10实验/笔记改进/共享坐标/coordinates.npz) · [shared_pca](build_projection.py) |
| [`umap` 共享 UMAP](../对外材料/展示图/01_类别特征的共享投影.png) | 复用同一个非线性映射，哪些局部结构仍清晰？ | [原始特征近邻率](../CIFAR10实验/笔记改进/共享坐标/geometry.csv) · [shared_umap](build_projection.py) |
| [`compare` 独立 t-SNE 与 UMAP](示例/06_独立投影对比.png) | 同一个时刻，两种方法呈现的类别混合程度是否接近？ | [二维与三维坐标](../report/源稿/插图/特征投影/投影坐标.npz) · [compare](build_projection.py) |
| [`heatmap` 准确率热图](示例/07_读出准确率热图.png) | 哪一层、哪一时刻更容易读出类别？ | [各层指标](../CIFAR10实验/results/metrics.csv) · [heatmap](build_results.py) |
| [`readout` 准确率点图](../对外材料/展示图/02_类别读出.png) | 固定输入和测试集后，两个模型与像素基线相差多少？ | [模型对照](../CIFAR10实验/方法学补试/CIFAR第二检查点/metrics.json) · [readout](build_results.py) |
| [`branching` 分叉误差图](../对外材料/展示图/03_反向分叉.png) | 扣除不同轨迹的机会同类率后，分叉时刻有何影响？ | [四个时刻](../CIFAR10实验/方法学补试/配对统计/branching.csv) · [branching](build_results.py) |
| [`intervention` 干预区间图](../对外材料/展示图/04_类别干预.png) | 首次观察到的效应在独立重复中能否确认？ | [逐批来源](../对外材料/展示图/README.md) · [intervention](build_results.py) |

图 01–04 的链接指向原答辩导出版本。重绘使用相同数值，字体、点的绘制顺序和版面可能略有差异。

## 比较不同时间步时，怎样选坐标？

### 共享坐标保留相对位置

| PCA · 前两个主成分 | UMAP · 同一个映射 |
|---|---|
| ![共享 PCA 的两个时间步](示例/05_共享PCA.png) | ![共享 UMAP 的两个时间步](../对外材料/展示图/01_类别特征的共享投影.png) |

[共享投影实验](../CIFAR10实验/笔记改进/共享坐标/geometry.py)把五个时间步的训练激活合并，共 20,000 行、每行 1,024 维。在训练集上拟合一次 PCA，保留 64 个主成分。线性图取前两个主成分，非线性图在这 64 维上拟合 UMAP。测试图只做变换。相同方法的两个面板锁定坐标范围，以便看出整体偏移和收缩。

读取 [coordinates.npz](../CIFAR10实验/笔记改进/共享坐标/coordinates.npz) 时，先按 `times` 找到时间步下标 `i`。下列数组的第一个下标取 0 表示原始激活，取 1 表示先按训练均值对齐到 t = 100。

| 取值 | 每个时间步的形状 | 用途 |
|---|---|---|
| `pc64[0, i, :, :2]` | 2,000 × 2 | 共享 PCA |
| `umap_xy[0, i]` | 2,000 × 2 | 共享 UMAP |
| `ids`、`y` | 各 2,000 项 | 按样本编号配对，按真实类别着色 |

**在自己的 Notebook 里换一对类别。** 以下示例从仓库根目录读取 t = 300 的共享坐标，突出猫和狗，其余类别保留为背景。换成自己的结果时，给 `xy` 传入 N × 2 数组，给 `labels` 传入同一行序的 N 个标签。

```python
import matplotlib.pyplot as plt
import numpy as np

with np.load("CIFAR10实验/笔记改进/共享坐标/coordinates.npz", allow_pickle=False) as data:
    i = data["times"].tolist().index(300)
    xy = data["umap_xy"][0, i]
    labels = data["y"]

fig, ax = plt.subplots(figsize=(7, 5))
other = ~np.isin(labels, [3, 5])
ax.scatter(*xy[other].T, s=5, c="#a4b0bb", alpha=0.35, linewidths=0)
for label, name, color, marker in [(3, "Cat", "#0072b2", "o"), (5, "Dog", "#d55e00", "^")]:
    ax.scatter(*xy[labels == label].T, s=15, c=color, marker=marker, alpha=0.8, label=name)
ax.set(aspect="equal", xlabel="UMAP 1", ylabel="UMAP 2", title="CIFAR-10   /   t = 300")
ax.legend(frameon=False)
plt.show()
```

### 独立投影展示每组内部的邻域

![二维 t-SNE 与 UMAP 的三组独立投影](示例/06_独立投影对比.png)

每格使用同一批 2,000 张测试图。各时间步的上采样特征先分别在训练集拟合 PCA 和标准化，再用 64 维测试特征独立拟合二维投影。类别标签只用于着色和事后统计。可以比较同一格内的混合程度。不能把图间平移、翻转或缩放当成样本移动。

| 方法 | 原实验设置 | 查看其他图 |
|---|---|---|
| t-SNE | 困惑度 30，PCA 初始化，自动学习率，最多 1,000 次迭代，种子 42 | [上采样层 2D／3D](../report/源稿/插图/特征投影/A1_上采样层_t-SNE.png) · [模型对照](../report/源稿/插图/特征投影/B1_模型对照_t-SNE.png) |
| UMAP | 15 个近邻，最小距离 0.1，欧氏距离，种子 42 | [上采样层 2D／3D](../report/源稿/插图/特征投影/A2_上采样层_UMAP.png) · [模型对照](../report/源稿/插图/特征投影/B2_模型对照_UMAP.png) |

**为什么 t = 100 有好几个百分数？** 共享图的 **65.35%** 来自 1,024 维原始激活。独立投影图的 **66.77%** 和 **68.06%** 分别来自二维 t-SNE 和二维 UMAP。这三个数都统计每张图最近的 15 张其他测试图中有多少同类，再对所有图取平均。**80.20%** 是分类器在 64 维输入上的测试准确率。投影会改变邻居，因此不能用二维同类率替代准确率。[完整指标表](../report/源稿/插图/特征投影/投影指标.csv)

[离线交互图](../report/类别特征投影_交互版.html)可下载到电脑后用浏览器打开。拖动三维点云旋转，悬停查看编号，点击图例筛选，双击图例单独查看一类。二维和三维坐标分别拟合。

## 怎样展示统计结果？

| 分叉时刻与误差线 | 干预方向与配对区间 |
|---|---|
| ![扣除跨轨迹机会率后的四个分叉时刻](../对外材料/展示图/03_反向分叉.png) | ![四组干预效应与区间](../对外材料/展示图/04_类别干预.png) |

- **热图**固定色阶为 0–100%。每格由一个独立训练的探针产生，行是输入或网络层，列是前向加噪时间步。若要研究同一个探针能否迁移到其他时刻，另看[跨时间步矩阵](../CIFAR10实验/跨时间步分析/cross_time.png)。
- **分叉图**按去噪方向从 t = 800 画到 60。点和误差线分别读取 `excess`、`low95`、`high95`，乘以 100 换算为百分点。晚期减早期的区间直接使用[轨迹配对结果](../CIFAR10实验/方法学补试/配对统计/branch_contrast.csv)，不相减两条误差线的端点。
- **干预图**用零线标出无差异的位置。每条轨迹先算正、负端点的“船概率减飞机概率”评分差，再减去对照方向的评分差。末两行共用一批轨迹，不能合并计数。可在 [Notebook](../演示/实验讲解.ipynb) 中查看按轨迹配对重采样的过程。
- **图像网格**可把同一条轨迹的不同干预并排展示。对照[配对终图](../CIFAR10实验/方法学补试/无关属性方向/同轨迹干预示例.png)和[绘图脚本](../CIFAR10实验/方法学补试/无关属性方向/examples.py)，注意个别图像无法代表总体效应。

## 重新拟合降维

重画只用 NumPy 和 Matplotlib。重新拟合还需按[环境与接入说明](../数据接入.md)准备实验依赖、对应的模型和特征。在实验副本中操作，以免改写现有结果。

| 目标 | 原始实现与输入 |
|---|---|
| 共享 PCA 和 UMAP | [geometry.py](../CIFAR10实验/笔记改进/共享坐标/geometry.py) 的 `project` 函数。先运行 [features.py](../CIFAR10实验/features.py) 恢复五个时间步的激活。 |
| CIFAR-10 独立投影 | [evaluate.py](../CIFAR10实验/evaluate.py) 的 `project` 函数读取重建后的 `features64.npz`。`--project-only` 生成[主实验的 16 组投影](../CIFAR10实验/results/projections.npz)。报告另含上采样层的独立坐标，见[附录数据说明](../report/源稿/插图/特征投影/读图与数据来源.md)。 |
| 圆形与方形的小样例 | [run_demo.py](../样例实验/run_demo.py) 拟合跨时间共享的 PCA。[tsne_projection.py](../样例实验/tsne_projection.py) 对 t = 24、0 分别标准化和拟合 25 维 PCA，再对 400 张测试图独立运行精确 t-SNE。见[样例复跑步骤](../样例实验/README.md)。 |

在仓库根目录执行 `python3 -B -m unittest -v 可视化.test_figures`，可核对六格二维近邻率、共享坐标范围、热图数值和配对区间。完整绘图入口见 [draw.py](draw.py)。
