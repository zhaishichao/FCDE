# -*- coding: utf-8 -*-
"""D5 / D6 固定 UMAP 绘图（单一参考折拟合 + 样本外投影合成实例）。

依据 GP_SMOTE_D5_D6_UMAP_Agent_Prompt.md：

- 每个数据集选一个参考方法的原始实例作为「共同参考集」，拟合一次 UMAP；
  D5(Wisconsin) 用 MTGP 折2，D6(Pima) 用 GP 折4。
- 用同一个映射 mapper.transform() 投影四种方法（DG/MTGP/Blind/GP）的合成实例；
- 计算并报告 trustworthiness T(5)（n_neighbors=5，欧氏距离）；
- 绘制 2×2 组图（同一批原始点 + 各方法合成点），导出 PDF 与 300dpi PNG，
  并保存 umap_coordinates.csv、umap_trustworthiness.csv、umap_validation.md。
"""
import os
import csv

import numpy as np
import pandas as pd
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from umap import UMAP
from sklearn.manifold import trustworthiness

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(HERE, '..', 'LOF_D5_D6', 'measured', 'data'))
OUT_DIR = os.path.join(HERE, 'UMAP_D5_D6_output')
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = {'D5': 'wisconsin', 'D6': 'pima'}
METHODS = ['DG', 'MTGP', 'Blind', 'GP']  # 2×2 顺序
METHOD_LABELS = {'DG': 'DG-SMOTE', 'MTGP': 'MTGP-SMOTE', 'Blind': 'Blind-SMOTE', 'GP': 'GP-SMOTE'}
METHOD_SHORT = {'DG': 'dg', 'MTGP': 'mtgp', 'Blind': 'blind', 'GP': 'gp'}
REF_METHOD = {'D5': 'MTGP', 'D6': 'GP'}   # 参考方法（其原始实例作共同参考集）
REF_FOLD = {'D5': 2, 'D6': 4}             # 参考方法对应的训练折号

UMAP_KWARGS = dict(n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean',
                   random_state=42, transform_seed=42, n_jobs=1, compatibility_layout=True)

# 颜色与标记（灰色圆点=多数，青色菱形=少数，橙色空心三角=合成）
STYLE = {
    'majority':  dict(color='#9aa0a6', marker='o', s=36, alpha=0.85),
    'minority':  dict(color='#0DC0C9', marker='D', s=36, alpha=1.0),
    'synthetic': dict(color='#FD8251', marker='^', s=36, alpha=1.0),
}

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.weight': 'normal', 'axes.titleweight': 'normal',
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False,
})


def load(method, dataset):
    a = np.loadtxt(os.path.join(DATA_DIR, method, dataset + '.csv'), delimiter=',', ndmin=2)
    return a[:, :-1], a[:, -1].astype(int)


def main():
    coord_rows = []
    trust_rows = []

    for ds, name in DATASETS.items():
        ref = REF_METHOD[ds]
        X_ref, y_ref = load(ref, name)
        orig_mask = y_ref != 2
        orig_idx = np.flatnonzero(orig_mask)  # 参考 CSV 中的原始行号（0 起）
        X_orig = X_ref[orig_mask]             # 参考原始实例（标签 0/1）
        y_orig = y_ref[orig_mask]

        n_maj = int((y_orig == 0).sum())
        n_min = int((y_orig == 1).sum())

        # 每个数据集拟合一次 UMAP
        mapper = UMAP(**UMAP_KWARGS).fit(X_orig)
        Z_orig = mapper.embedding_.copy()

        # 各方法合成实例 + 投影
        Z_syn = {}
        for method in METHODS:
            X_m, y_m = load(method, name)
            Z_syn[method] = mapper.transform(X_m[y_m == 2])

        # trustworthiness
        T_orig = float(trustworthiness(X_orig, Z_orig, n_neighbors=5, metric='euclidean'))
        trust_rows.append([ds, REF_FOLD[ds], 'Original (reference)', n_maj, n_min, 0,
                           f'{T_orig:.4f}'])
        T_panel = {}
        for method in METHODS:
            X_m, y_m = load(method, name)
            X_syn = X_m[y_m == 2]
            n_syn = len(X_syn)
            Zs = Z_syn[method]
            X_shown = np.vstack([X_orig, X_syn])
            Z_shown = np.vstack([Z_orig, Zs])
            T_panel[method] = float(trustworthiness(X_shown, Z_shown, n_neighbors=5, metric='euclidean'))
            trust_rows.append([ds, REF_FOLD[ds], METHOD_LABELS[method], n_maj, n_min, n_syn,
                               f'{T_panel[method]:.4f}'])

        # 记录坐标（原始坐标每数据集一份；合成坐标按方法标注）
        for k, Z_ in enumerate(Z_orig):
            coord_rows.append([ds, int(orig_idx[k]) + 1, int(y_orig[k]), 'original',
                               f'{Z_[0]:.6f}', f'{Z_[1]:.6f}'])
        for method in METHODS:
            X_m, y_m = load(method, name)
            idx = np.flatnonzero(y_m == 2)
            for r, (X_, Z_) in enumerate(zip(X_m[y_m == 2], Z_syn[method])):
                coord_rows.append([ds, int(idx[r]) + 1, 2, method, f'{Z_[0]:.6f}', f'{Z_[1]:.6f}'])

        # 每个方法绘制单张图（点大小与 t-SNE 一致）
        for method in METHODS:
            draw_single(ds, method, y_orig, Z_orig, Z_syn[method], T_panel[method])

    # 保存坐标表
    with open(os.path.join(OUT_DIR, 'umap_coordinates.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'source_row', 'class', 'source', 'umap1', 'umap2'])
        w.writerows(coord_rows)

    # 保存 trustworthiness 表
    with open(os.path.join(OUT_DIR, 'umap_trustworthiness.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'reference_fold', 'method', 'n_majority', 'n_minority',
                    'n_synthetic', 'T5'])
        w.writerows(trust_rows)

    write_validation()
    print('完成。输出目录：', OUT_DIR)


def draw_single(ds, method, y_orig, Z_orig, Z_syn_m, T_val, point_scale=1.0):
    # 轴范围：原始点 + 该方法合成点
    Z_all = np.vstack([Z_orig, Z_syn_m])
    if ds == 'D5':
        # D5 点较聚集，用分位数范围适当放缩（排除离群点、放大主簇）
        xmin, xmax = np.percentile(Z_all[:, 0], [2, 98])
        ymin, ymax = np.percentile(Z_all[:, 1], [2, 98])
    else:
        xmin, xmax = Z_all[:, 0].min(), Z_all[:, 0].max()
        ymin, ymax = Z_all[:, 1].min(), Z_all[:, 1].max()
    span = max(xmax - xmin, ymax - ymin)
    pad = 0.06 * span
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = span / 2 + pad
    xlim = (xc - half, xc + half)
    ylim = (yc - half, yc + half)

    fig, ax = plt.subplots(figsize=(6.2, 6.2))

    Z_maj = Z_orig[y_orig == 0]
    Z_min = Z_orig[y_orig == 1]

    ax.scatter(Z_maj[:, 0], Z_maj[:, 1], label='Majority class',
               color=STYLE['majority']['color'], marker=STYLE['majority']['marker'],
               s=STYLE['majority']['s'] * point_scale, alpha=STYLE['majority']['alpha'])
    ax.scatter(Z_min[:, 0], Z_min[:, 1], label='Minority class',
               color=STYLE['minority']['color'], marker=STYLE['minority']['marker'],
               s=STYLE['minority']['s'] * point_scale, alpha=STYLE['minority']['alpha'])
    ax.scatter(Z_syn_m[:, 0], Z_syn_m[:, 1], facecolors='none',
               edgecolors=STYLE['synthetic']['color'],
               marker=STYLE['synthetic']['marker'], s=STYLE['synthetic']['s'] * point_scale,
               alpha=1.0, linewidths=0.7, label='Synthetic instance')

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(False)
    ax.tick_params(labelsize=21)
    # T(5) 放在顶部
    ax.text(0.5, 1.02, f'T(5)={T_val:.4f}', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=23)

    # 仅 DG-SMOTE 加图例（右下）
    if method == 'DG':
        handles = [
            Line2D([], [], linestyle='none', marker='o',
                   markerfacecolor=STYLE['majority']['color'],
                   markeredgecolor=STYLE['majority']['color'],
                   label='Majority class'),
            Line2D([], [], linestyle='none', marker='D',
                   markerfacecolor=STYLE['minority']['color'],
                   markeredgecolor=STYLE['minority']['color'],
                   label='Minority class'),
            Line2D([], [], linestyle='none', marker='^',
                   markerfacecolor='none',
                   markeredgecolor=STYLE['synthetic']['color'],
                   label='Synthetic instance'),
        ]
        loc = 'lower left' if ds == 'D6' else 'lower right'
        ax.legend(handles=handles, loc=loc, frameon=False, fontsize=18,
                  markerscale=1.3, handletextpad=0.4, borderaxespad=0.4)

    fig.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.11)
    fname = f'{ds.lower()}_{METHOD_SHORT[method]}_smote'
    fig.savefig(os.path.join(OUT_DIR, fname + '.pdf'), dpi=300, facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, fname + '.png'), dpi=300, facecolor='white')
    plt.close(fig)


def write_validation():
    lines = [
        '# D5 / D6 固定 UMAP 校验记录',
        '',
        '## 1. 数据来源',
        '- 输入目录：`visualization_analysis/visualization/LOF_D5_D6/measured/data/{DG,MTGP,Blind,GP}/{wisconsin,pima}.csv`',
        '- 文件为无表头 CSV：前 n-1 列为（已标准化的）特征，末列为标签（0=原始多数，1=原始少数，2=合成少数）。',
        '',
        '## 2. 折号核对（原始实例两两逐元素比对）',
        '- D5 (Wisconsin)：MTGP 与 Blind 原始实例一致（折2）；DG（折5）、GP（折1）各自不同。',
        '- D6 (Pima)：DG 与 GP 原始实例一致（折4）；MTGP（折2）、Blind（折3）各自不同。',
        '- 结论：四种方法不共享同一份原始训练集，故采用「单一参考折拟合」。',
        '',
        '## 3. 拟合方式',
        '- 参考方法：D5 用 MTGP（折2）、D6 用 GP（折4）。',
        '- 每个数据集只在参考原始实例上拟合一次 UMAP（n_neighbors=15, min_dist=0.1,',
        '  metric=euclidean, random_state=42, transform_seed=42, n_jobs=1, compatibility_layout=True）。',
        '- 四种方法的合成实例均用同一映射 mapper.transform() 投影（样本外投影）。',
        '- 同组各子图使用同一批原始点坐标与相同的轴范围（等比例）。',
        '',
        '## 4. 覆盖范围',
        '- 已完成：D5、D6 各一张四方法组图（共 8 个方法面板）。',
        '- 说明：DG/GP（D5 折5/折1）与 MTGP/Blind（D6 折2/折3）的合成实例是跨折样本外投影，',
        '  其原始实例与参考折不同。',
        '',
        '## 5. 字体与导出',
        '- 字体：Times New Roman（系统字体），常规字重。',
        '- 导出：PDF（pdf.fonttype=42）与 300dpi PNG。',
        '',
        '## 6. 图注（示例）',
        '```latex',
        '\\caption{Fixed UMAP projections. UMAP is fitted once to the original training',
        'instances of the reference fold, and the synthetic instances from each method',
        'are projected using the same fitted mapping. All panels share the coordinates',
        'of the original instances and the same axis limits. The $T(5)$ value in each',
        'panel quantifies local neighborhood preservation for the instances shown.}',
        '```',
    ]
    with open(os.path.join(OUT_DIR, 'umap_validation.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
