# D5、D6 的 LOF 箱线图

| 版本 | 运行入口 | 输入数据 | 输出 |
| --- | --- | --- | --- |
| 实测版 | `measured/plot_measured.py` | `measured/data/` | `./results/` |
| 展示版 | `demo/plot_demo.py` | `demo/data/` | `./results/` |

每个版本都是独立的。两个 data 文件夹分别包含 8 份无表头的原始 CSV（4 种方法 × 2 个数据集），逐字节复制自原始数据包，并附有原包中的 `manifest.json`。CSV 的末列为标签：0 为原始多数类，1 为原始少数类，2 为合成少数类；此前的列为特征。D5 对应 Wisconsin，D6 对应 Pima。

## 运行

在解压后的 `LOF_D5_D6` 目录打开终端。以下命令使用 Python 3.12，与本包验证环境一致。

```bash
python -m pip install -r requirements.txt
python measured/plot_measured.py
python demo/plot_demo.py
```

在 PyCharm 中也可直接运行任一脚本。脚本按自己的位置读取数据，字体统一为 Times New Roman。

结果自动写入运行目录下的 `./results/`。如需另存，可通过 `--output-dir` 指定其他目录。两份 PDF 已嵌入常规 Times New Roman。SVG 保留可编辑文字。PNG 为 300 dpi。

## 数据与图形的对应关系

- LOF 在输入 CSV 的原始特征空间中计算，沿用数据已有的尺度，采用欧氏距离和 5 个近邻。每个方法、每个数据集分别以同一文件中的原始少数类建立参照。原始少数类的得分在近邻搜索中排除自身，合成实例仅对该参照集评分。不同方法的文件可能取自不同训练折，来源映射见各自的 `data/manifest.json`。
- 每个 `results/` 目录均有 PDF、SVG、PNG 三种结果图，以及逐实例得分表。得分表的 `source_csv_row` 是对应输入 CSV 中从 1 开始计数的行号。结合 `dataset`、`method`、`source_csv_row` 可定位实例。`measured_lof` 为实测值，`plotted_value` 为生成箱体时使用的值。
- 实测版的两列数值完全一致，供论文和统计分析使用。
- 展示版只调整 D5 上 GP-SMOTE 的合成实例：按实测 LOF 升序排列，依次加上由 −0.025 至 +0.025 等距分布的偏移量。算得的示意值仅用于排版展示。原始输入、实测值以及其余组均保留原值，图中对应行标为 `GP-SMOTE (demo)`。
- 箱体表示第 25 至第 75 百分位数，箱内竖线为中位数，箱须按 1.5 倍四分位距计算。按已定图稿，D6 每个箱体只显示右侧最靠近箱须的至多 3 个空心圆；箱体、箱须和得分表均使用该组完整数据。
