# 简单样例：跑通图像扩散模型的潜在语义分析

[项目首页](../README.md) · [共享 PCA 与独立 t-SNE](../可视化/README.md) · [CIFAR-10 结果对照](../CIFAR10实验/README.md)

这是一个可在 CPU 上运行的小型教学实验。它使用合成的圆形/方形图像，从头训练一个真实 DDPM，随后完成特征提取、线性探针、PCA/t-SNE、反向轨迹分叉和内部特征干预。

目标是得到可追溯的实际数值与图像，验证分析流程。模型是三层 MLP 噪声预测器，图像为 12×12 灰度；这些结果限定于这个小模型，不代表 Stable Diffusion、DiT 等基础模型的效果。

## 实验的一个完整循环

```mermaid
flowchart TD
    A[独立生成圆形与方形图片] --> B[无条件 DDPM 噪声预测训练]
    B --> C[训练后冻结模型]
    C --> D[真实图片加噪并提取 x_t 与 h1/h2/h3]
    D --> E[训练集拟合探针与 PCA，验证集选探针超参数]
    E --> F[测试集成绩、PCA 与 t-SNE]
    C --> G[从纯噪声生成，保存真实中间状态]
    G --> H[复制同一状态，用独立后续噪声分叉]
    H --> I[同类概率、机会基线与细节差异]
    D --> J[从训练集计算候选特征方向]
    J --> K[相同采样噪声下做定向与等范数随机干预]
    K --> L[输出形状评分、位置变化和参考图距离]
```

## 数据和模型

- [数据接入](shape_data.py)读取每轮 `summary.json` 中的配置，在内存中调用 [make_shapes](diffusion.py) 生成三个划分。主实验和试跑的种子依次为 42、43、44。跨检查点复核共用相同的训练、验证划分，额外测试图由[固定方案](跨检查点复核/protocol.json)中的种子 26091201 生成。
- 训练、投影、重新评分和跨检查点复核均无需下载或保存输入图像。存档保留配置、生成图、探针得分、投影坐标、分叉与干预记录及报告。虚拟环境、模型权重和隐藏层特征缓存已清理。前向加噪的像素基线在内存中计算。
- 两类：圆形与方形，标签为 0、1。每一对共享位置、尺寸与亮度，两种形状面积近似一致，减少面积这个简单分类线索。
- 训练 1600、验证 400、测试 400 张；各集合以独立种子生成。代码检查不同集合没有完全相同的图片。
- 无条件训练：模型只接收带噪图像和时间索引，不接收形状标签。损失为真实噪声与预测噪声的 MSE。
- 三层 MLP，隐藏维度 256；cosine 噪声调度，64 个扩散步；默认 20000 次更新，batch size 128，固定种子 42。
- 使用验证噪声 MSE 选择 EMA 检查点；分析阶段冻结模型。随机网络基线为训练前同一网络的副本。

## 重建环境与基础测试

阅读[主实验报告](results/实验结果.md)和[试跑报告](pilot_run_3500/实验结果.md)无需安装依赖。运行代码时，从项目根目录进入样例目录，使用 Python 3.12 和[锁定的依赖版本](requirements.lock.txt)。[简版依赖](requirements.txt)列出四个主要库。

```bash
cd 样例实验
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -B -m unittest -v test_diffusion test_projection
(cd 跨检查点复核 && ../.venv/bin/python -B -m unittest -v test_replicate)
```

以上测试会核对两轮投影文件和数据划分的指纹。没有特征缓存时，自动跳过依赖特征的重建测试。完整投影测试需要两轮特征缓存，跨检查点回放需要三份权重，详见下文。

只读取数据划分时，在样例目录执行以下 Python 代码。

```python
from pathlib import Path
from shape_data import load_splits

splits = load_splits(Path("results"))
train_images, train_labels = splits["train"]
print(train_images.shape, train_labels.shape)  # (1600, 144) (1600,)
```

## 隔离复跑与重新评分

`run_demo.py` 固定写入**脚本所在目录**的 `results/`。在 `样例实验/` 下执行以下命令，将脚本复制到新的临时目录。先跑 3,500 步并移走本轮结果，再跑 20,000 步。两轮均会生成新的 `checkpoint.pt` 和 `features.npz`，原存档保持不变。

```bash
py="$PWD/.venv/bin/python"
work="$(mktemp -d)" &&
cp ./*.py "$work/" &&
printf '复跑目录 %s\n' "$work" &&
"$py" -u "$work/run_demo.py" --train-steps 3500 --seed 42 &&
mv "$work/results" "$work/pilot_run_3500" &&
"$py" -u "$work/run_demo.py" --train-steps 20000 --seed 42 &&
(cd "$work" && "$py" -B -m unittest -v test_projection)
```

最后一条命令核验本次复跑的两份投影。需要重跑主实验分析时，在同一终端执行 `"$py" "$work/run_demo.py" --reuse`。脚本先检查配置和源码来源，再使用复跑目录内的 EMA 权重。

若只想重新评分，无需训练、权重或特征。以下命令单独复制两轮存档，更新副本的预测标签、统计、图表和报告。原图与分叉、干预记录均来自已有存档。

```bash
scores="$(mktemp -d)" &&
cp -R results pilot_run_3500 "$scores/" &&
cp ./*.py "$scores/" &&
printf '重评目录 %s\n' "$scores" &&
.venv/bin/python "$scores/run_demo.py" --rescore "$scores/results" &&
.venv/bin/python "$scores/run_demo.py" --rescore "$scores/pilot_run_3500"
```

### 单独核验 t-SNE

两轮复跑完成后，可在同一终端逐轮复算投影。在临时目录内重算坐标和图像，并与复跑输出逐项比对。

```bash
"$py" "$work/tsne_projection.py" "$work/results" --verify
"$py" "$work/tsne_projection.py" "$work/pilot_run_3500" --verify
```

要另存输出，将 `--verify` 换成 `--out` 并指定空目录或新路径。复算按 `features.npz` 的原始行序取 t=24、0 的 h2。每个时刻在训练集拟合标准化与完整 SVD 的 25 维 PCA，在 400 个测试样本上单独拟合精确算法（exact）t-SNE。固定随机种子，scikit-learn 的 n_jobs 和 threadpoolctl 管理的线程池上限均为 1。标签只用于着色。各轮的 `tsne_manifest.json` 记录输入与脚本指纹、具体参数、软件版本、坐标和 PNG/SVG 的 SHA-256。核验要求输入文件、投影设置及重建的两个坐标文件和两张图逐字节一致。运行环境与脚本 SHA-256 用于追溯，若单独变化只作提示。换系统或库后仍可运行同一命令。若坐标或图像文件实际变化，会报告失败。

每轮的 `legacy_tsne/` 原样保存修复前已有的 t=0、24 坐标及两种格式的旧图，其 SHA-256 可核对旧文件是否被改动。20,000 步主实验旧图在复核时与重算坐标不一致，无法确定差异来源。3,500 步试跑也保留了旧文件，这项归档操作本身不说明旧试跑坐标有误。`--verify` 核对的是每轮上一级目录现行清单所指的新坐标和图，不会覆盖历史文件。投影只用于展示，切换图版本不改变探针、采样轨迹、分叉或干预指标。

## 怎样阅读结果

先看[主实验报告](results/实验结果.md)和[试跑报告](pilot_run_3500/实验结果.md)。

需要独立核查生成图的形状比例时，可使用[匿名盲评包](盲评/评阅材料.zip)。200 张图均未显示模型判定，填写方式见[盲评说明](盲评/README.md)。当前尚无人工评分。

| 文件 | 用途 |
|---|---|
| `01_training.png` | 噪声预测训练与固定验证损失 |
| `02_generated.png` | 检查真实生成质量和类别覆盖 |
| `03_probe_heatmap.png` | 表示类型×噪声水平的测试线性探针 macro-F1 |
| `04_pca.png` | 各表示在共享跨时间坐标中的二维结构 |
| `05_tsne.png`、`tsne_manifest.json` | 两个时刻分别拟合的投影及复算清单，坐标不能跨图比较 |
| `06_branching.png`、`07_branch_examples.png` | 同状态分叉的统计与终图 |
| `08_intervention.png`、`09_edit_examples.png` | 候选方向干预与随机对照 |
| `summary.json`、`probe_metrics.csv` | 配置、依赖版本、源码哈希与全部数值 |
| `generated.npz` | 生成图与两种自动评价器的分类结果 |
| `branches_t*.npz`、`intervention_outputs.npz` | 分叉状态、终图和干预方向 |

前向索引 t 越大噪声越强。图中时间按 63→0 排列，生成方向从左向右。特征分析中的图片来自前向加噪；分叉分析则取真实反向采样状态，二者不同。

## 每一步验证什么？

1. **探针**：给一个简单分类器内部特征，看它能否预测原图类别。标准化在训练集拟合，正则参数在验证集选，测试集只评估。比较带噪像素、训练网络和随机网络，避免把任务本身的简单结构全归功于扩散训练。
2. **投影**：按已知标签着色查看结构。PCA 在训练集拟合；t-SNE 只用于展示，不输入探针，也不参与模型选择。投影聚集不等于因果语义。
3. **分叉**：每个中间状态复制四次，各分支使用独立后续噪声。评价器用干净训练图的原始像素拟合逻辑回归，验证集选择 C。另用原像素 5 近邻交叉检查；对有标签测试图施加背景扰动检验稳健性。生成图标签是预测值，不能当作真实标签。
4. **干预**：预先选 h2、t=16，使用训练集配对图像特征的方形减圆形均值差作为候选方向，在 t=12–20 加到原生 h2。定向与随机方向等范数；各强度共用初始噪声及后续噪声。零干预必须与基线完全相同。
5. **解释**：同时检查目标形状评分、非目标位置变化和生成图片。方向能否控制语义由实际结果决定，不要求它一定有效。

同类概率需要与类别比例形成的机会基线比较：如果几乎只生成圆形，同类概率会很高，但不支持好的类别分化。3,500 步试跑与 20,000 步主实验的存档图像均已用两种原像素评价器重新评分。旧标准化评价器的类别比例受背景残差干扰，不能作为模型偏向圆形的依据。

## 验证范围

**历史投影核验**需在存档副本中补齐与[主实验投影清单](results/tsne_manifest.json)和[试跑投影清单](pilot_run_3500/tsne_manifest.json)各自 SHA-256 匹配的 `features.npz`，再对副本运行 `tsne_projection.py 目录 --verify`。新跑的特征能否用于历史核验，取决于指纹是否一致。清单中的 `generated_splits` 是在内存中按原顺序压缩重建的数据包指纹，与原数据包一致。

[历史文件指纹](清理前指纹.json)记录更早一次清理前的校验值。当时两轮特征包各移除了 18 个带噪像素数组，保留 72 个数组，投影坐标及 PNG、SVG 未变。本次清理移除了两份特征包。

**历史跨检查点核验**需要在样例目录副本中恢复 `results/checkpoint.pt` 以及 `跨检查点复核/seed_107/` 和 `seed_271/` 下的原始 `checkpoint.pt`。在副本的 `跨检查点复核/` 下运行 `"$py" -B replicate.py --verify`，核对划分、权重、读出得分、干预终图及统计表。[复核清单](跨检查点复核/manifest.json)记录了移除 `test_images` 后的结果包与脚本指纹。[固定方案](跨检查点复核/protocol.json)保留训练时的源码指纹，因此会提示 `run_demo.py` 有变更。重训会写入当前源码指纹，无法保证还原原始权重文件的 SHA-256。

如需开展新的跨检查点实验，将复核目录的 Python 脚本和方案复制到 `$work/跨检查点复核/`。核对新主实验的配置和数据后，只在新方案中记录当前源码和主权重的 SHA-256，保留历史方案不变。在新目录中依次用 `"$py"` 执行 `train.py --seed 107`、`train.py --seed 271`、`replicate.py` 和 `replicate.py --verify`。这些结果仅核验本次新实验。

`test_diffusion.py` 检验前向闭式加噪、已知真实噪声下的反向后验均值、零干预回放、分叉的独立后续噪声和数据划分独立性。完整命令另行检查有限损失、非重复划分、零干预一致性，并实际生成所有报告与图表。

这是单一种子、一个随机干预对照的小样例。分叉的 95% 区间按原始轨迹 bootstrap；它不涵盖重新训练模型带来的不确定性。未报告 FID、训练样本记忆率或隐私安全性结论。
