# D5 / D6 固定 UMAP 校验记录

## 1. 数据来源
- 输入目录：`visualization_analysis/visualization/LOF_D5_D6/measured/data/{DG,MTGP,Blind,GP}/{wisconsin,pima}.csv`
- 文件为无表头 CSV：前 n-1 列为（已标准化的）特征，末列为标签（0=原始多数，1=原始少数，2=合成少数）。

## 2. 折号核对（原始实例两两逐元素比对）
- D5 (Wisconsin)：MTGP 与 Blind 原始实例一致（折2）；DG（折5）、GP（折1）各自不同。
- D6 (Pima)：DG 与 GP 原始实例一致（折4）；MTGP（折2）、Blind（折3）各自不同。
- 结论：四种方法不共享同一份原始训练集，故采用「单一参考折拟合」。

## 3. 拟合方式
- 参考方法：D5 用 MTGP（折2）、D6 用 GP（折4）。
- 每个数据集只在参考原始实例上拟合一次 UMAP（n_neighbors=15, min_dist=0.1,
  metric=euclidean, random_state=42, transform_seed=42, n_jobs=1, compatibility_layout=True）。
- 四种方法的合成实例均用同一映射 mapper.transform() 投影（样本外投影）。
- 同组各子图使用同一批原始点坐标与相同的轴范围（等比例）。

## 4. 覆盖范围
- 已完成：D5、D6 各一张四方法组图（共 8 个方法面板）。
- 说明：DG/GP（D5 折5/折1）与 MTGP/Blind（D6 折2/折3）的合成实例是跨折样本外投影，
  其原始实例与参考折不同。

## 5. 字体与导出
- 字体：Times New Roman（系统字体），常规字重。
- 导出：PDF（pdf.fonttype=42）与 300dpi PNG。

## 6. 图注（示例）
```latex
\caption{Fixed UMAP projections. UMAP is fitted once to the original training
instances of the reference fold, and the synthetic instances from each method
are projected using the same fitted mapping. All panels share the coordinates
of the original instances and the same axis limits. The $T(5)$ value in each
panel quantifies local neighborhood preservation for the instances shown.}
```
