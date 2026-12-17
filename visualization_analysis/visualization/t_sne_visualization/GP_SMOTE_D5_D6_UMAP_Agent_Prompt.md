# D5 和 D6 固定 UMAP 绘图任务

根据用户给出的 t-SNE 绘图代码和高维输入数据，实际绘制 **D5 和 D6 两组 UMAP 图**。每组展示 DG-SMOTE、MTGP-SMOTE、Blind-SMOTE、GP-SMOTE 四种方法。复用原代码中适用的读数、方法顺序与排版设置。

审稿人希望四种方法的图在同一个投影中可比，并要求量化二维图对高维结构的保留程度。**每个数据集只在共同的原始训练集上拟合一次 UMAP，再用同一个模型投影四种方法的合成实例。** 同一数据集的各子图使用相同的原始点坐标、坐标轴范围和比例，并报告 trustworthiness \(T(5)\)。

## 1. 确认数据和标签

1. 阅读原 t-SNE 代码，列出每个「数据集 × 方法」对应的输入文件、特征列、标签列、训练划分或折号、生成批次和已有预处理。绘图输入使用高维特征。沿用原图中与本次任务相关的数据集及运行设置。
2. 标签 `2` 表示合成少数类。**只数标签 `0` 和 `1` 的原始行**，数量较多的一类为原始多数类，数量较少的一类为原始少数类。用每个数据集的共同原始训练集确定一次映射，随后在四个子图中使用同一映射。核对两种原始标签均存在。若计数相同，依据原实验的类别定义识别。
3. 分离原始实例和合成实例。检查各方法的特征列数、列顺序、数值尺度及缺失值情况。UMAP 只接收特征，标签和实例 ID 用于核对和绘图。保留真实实例、重复值和合成实例的数量。

## 2. 核实共同的原始训练集

对 D5、D6 分别完成以下核对。

- 优先依据原实验配置确认四种方法的合成实例**均来自同一份重采样前的原始训练集**。若各方法文件均含完整原始实例，用实例 ID，或按特征值和类别标签比对原始行的多重集合，保留重复行的计数。排除文件行顺序造成的表面差异。若数值精度有差异，先核实导出和预处理过程，再记录用于比对的容差及依据。
- 若某种方法的输出文件只保留了部分原始实例，依据划分记录或生成日志确认它使用了同一份重采样前训练集，并将完整的共同训练集作为各面板的参考。若特征尺度不同，依据已有预处理参数或原始导出将各方法数据统一到可核实的特征空间。
- 若四种方法来自不同训练划分，先在用户提供的目录中寻找同一划分的对应结果。若已有相关方法的可执行实现，按原实验设置在已选的共同训练划分上补生成缺少的方法，使用同一输入特征和预处理。根据实验记录选择划分。
- 旧数据可用于定位问题。此前核实过 D5 的 MTGP-SMOTE 与 Blind-SMOTE 共享第 2 折原始训练集，D6 的 DG-SMOTE 与 GP-SMOTE 共享第 4 折原始训练集。以本次文件重新核对。若缺少同划分的合成输出或可运行的生成代码，先交付能核实的同划分子图，并在报告里列出缺少的方法、划分和所需文件，明确图的覆盖范围。正式的四方法对比以四种合成输出均通过上述核对为完成条件。

## 3. 拟合一次 UMAP 并投影各方法的合成实例

1. 以通过核对的共同原始训练集作为 `X_original`，包含原始多数类和少数类。使用无监督 UMAP。若输入已按同一规则完成预处理，直接使用该特征空间。若需重新标准化，仅用共同原始训练集拟合标准化器，再把同一变换用于原始数据和四种合成数据。
2. 默认使用二维 UMAP，设 `n_neighbors=15`、`min_dist=0.1`、`metric="euclidean"`、`random_state=42`、`transform_seed=42` 和 `n_jobs=1`。记录实际参数与软件版本。每个数据集内四种方法共用这一模型，D5 和 D6 分别拟合。
3. 从拟合后的 `embedding_` 保存原始实例坐标。各方法的合成实例分别调用同一模型的 `transform()`。每张子图直接复用原始实例坐标。运行后检查各次变换前后的原始嵌入一致。

```python
from umap import UMAP

# 原始训练集与各方法的合成实例已经核对，并处在同一特征空间。
mapper = UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    random_state=42,
    transform_seed=42,
    n_jobs=1,
).fit(X_original)

Z_original = mapper.embedding_.copy()
Z_synthetic_by_method = {
    method: mapper.transform(X_synthetic)
    for method, X_synthetic in X_synthetic_by_method.items()
}
```

## 4. 计算并报告 trustworthiness

- 用 `sklearn.manifold.trustworthiness` 计算 \(T(5)\)，设 `n_neighbors=5`，高维距离与 UMAP 输入一致。先计算共同原始训练集在固定投影下的 \(T(5)\)，作为参考。
- 对每一种方法，将共同原始实例和该方法的合成实例按相同顺序拼接高维特征及二维坐标，分别计算该面板的 \(T(5)\)。使用与绘图相同的数组。\(T(5)\) 中的 5 是评价用的近邻数，UMAP 拟合的近邻参数为 15。
- 在每个子图注明实算的 \(T(5)\)，例如使用四位小数。另保存每组和每个方法的原始多数类、原始少数类及合成实例数量和 \(T(5)\)。用 \(T(5)\) 说明局部邻域的保留程度。若要解释全局距离、类簇或分类边界，结合原高维特征空间的证据。

```python
import numpy as np
from sklearn.manifold import trustworthiness

T_original = trustworthiness(X_original, Z_original, n_neighbors=5, metric="euclidean")
for method, X_synthetic in X_synthetic_by_method.items():
    X_shown = np.vstack([X_original, X_synthetic])
    Z_shown = np.vstack([Z_original, Z_synthetic_by_method[method]])
    T_shown = trustworthiness(X_shown, Z_shown, n_neighbors=5, metric="euclidean")
    # 将当前数据集、方法、样本数和 T_shown 写入结果表。
```

## 5. 绘制论文用图

- **每个数据集一张组图**。优先保留对应 t-SNE 组图的布局和方法顺序，默认使用 \(2\times2\) 布局，依次为 DG-SMOTE、MTGP-SMOTE、Blind-SMOTE 和 GP-SMOTE。组标题用 D5 或 D6，子图标题用方法名。
- 各子图绘制同一批原始点，再叠加相应方法的合成点。用颜色和形状同时区分三类实例。可用灰色圆点表示原始多数类、青色菱形表示原始少数类、橙色空心三角形表示合成少数类。全组只保留一个居中的顶部图例。
- 每组以共同原始点和四组投影后的合成点确定轴范围。各子图共享横纵轴范围、刻度和等比例坐标，轴名称用 `UMAP 1` 和 `UMAP 2`。保留实际绘制数据的完整范围，统一各方法的点大小、透明度和图层顺序。
- 延用论文的 Times New Roman 字体和常规字重。检查标题、图例和 \(T(5)\) 标注的间距。使用真实字体文件或系统字体，并记录实际字体。导出矢量 PDF 和 300 dpi 以上 PNG。

可按实算结果补充下列英文图注。将图中的三个类别与图例名称对应。

```latex
\caption{Fixed UMAP projections for D5. UMAP is fitted once to the
original training instances, and the synthetic instances from each
method are projected using the same fitted mapping. All panels share
the coordinates of the original instances and the same axis limits.
The $T(5)$ value in each panel quantifies local neighborhood
preservation for the instances shown.}
```

## 6. 交付与验收

将输出写入单独目录，保存原 t-SNE 脚本和输入文件。请运行绘图代码并检查导出效果，再交付以下结果。

| 交付项 | 内容 |
|---|---|
| `D5_fixed_UMAP.pdf`、`D6_fixed_UMAP.pdf` 及对应 PNG | 两组论文用图。训练划分或覆盖方法有缺失时，准确标注已完成的范围 |
| 绘图代码及运行说明 | 实际入口、输入路径、参数、随机种子、预处理和依赖版本 |
| `umap_coordinates.csv` | 数据集、实例 ID 或源行号、类别、数据来源与二维坐标。共同原始坐标每个数据集保存一份，合成坐标标出所属方法 |
| `umap_trustworthiness.csv` | 数据集、训练划分、方法、原始多数类和少数类数、合成实例数、\(T(5)\) |
| `umap_validation.md` | 源文件与划分匹配记录、原始标签映射、每组的拟合次数、原始嵌入一致性检查、图注和已完成范围 |

交付前核对每个方法面板的合成点数、标签映射和 \(T(5)\) 与结果表一致。数据齐全时，两张组图共八个方法面板。每个数据集保留一个 UMAP 拟合记录。同组原始坐标逐点一致、图例能区分三类、坐标范围相同，并检查 PDF 和 PNG 的版面。

参考 [UMAP 样本外投影文档](https://umap-learn.readthedocs.io/en/latest/transform.html)。
