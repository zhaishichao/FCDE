# -*- coding: utf-8 -*-
"""D5 / D6 五次运行的固定 UMAP 绘图。

- 数据源：C:/Users/sc_zh/Desktop/tsne/{bs和mt,ds和dg}/{wisconsin,pima}_{1..5}_X_train_res_{suffix}.csv
- 方法映射（文件后缀）：bs=Blind-SMOTE、mt=MTGP-SMOTE、dg=DG-SMOTE、ds=GP-SMOTE
- 每个数据集 × 每次运行：只用原始多数类+少数类拟合一次 UMAP，再用同一模型
  transform() 投影四种方法的合成实例。
- 输出：每个数据集 5 张组图（每张 2×2：DG、MTGP、Blind、GP），T(5) 标注在子图顶部。
"""
import os
import csv

import numpy as np
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from umap import UMAP
from sklearn.manifold import trustworthiness

warnings.filterwarnings("ignore")

DATA_DIR = 'C:/Users/sc_zh/Desktop/tsne'
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'UMAP_D5_D6_runs')
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = {'D5': 'wisconsin', 'D6': 'pima'}
# 2×2 顺序：DG、MTGP、Blind、GP
METHOD_ORDER = ['DG', 'MTGP', 'Blind', 'GP']
METHOD_LABELS = {'DG': 'DG-SMOTE', 'MTGP': 'MTGP-SMOTE', 'Blind': 'Blind-SMOTE', 'GP': 'GP-SMOTE'}
# 方法 -> (文件夹, 文件后缀)
SUFFIX = {
    'DG': ('ds和dg', 'dg'),
    'MTGP': ('bs和mt', 'mt'),
    'Blind': ('bs和mt', 'bs'),
    'GP': ('ds和dg', 'ds'),
}

# 配色与原 t-SNE 一致
COLORS = {'majority': '#3FADFF', 'minority': '#0DC0C9', 'synthetic': '#FD8251'}

UMAP_KWARGS = dict(n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean',
                   random_state=42, transform_seed=42, n_jobs=1, compatibility_layout=True)

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.weight': 'normal', 'axes.titleweight': 'normal',
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False,
})


def load(method, ds, run):
    folder, suffix = SUFFIX[method]
    path = os.path.join(DATA_DIR, folder, f'{ds}_{run}_X_train_res_{suffix}.csv')
    a = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return a[:, :-1], a[:, -1].astype(int)


def main():
    t_rows = []
    for ds_key, ds in DATASETS.items():
        for run in range(1, 6):
            # 加载四方法
            data = {m: load(m, ds, run) for m in METHOD_ORDER}
            # 原始实例（四方法同一折，取第一个方法）
            X0, y0 = data[METHOD_ORDER[0]]
            orig_mask = y0 != 2
            X_orig = X0[orig_mask]
            y_orig = y0[orig_mask]

            mapper = UMAP(**UMAP_KWARGS).fit(X_orig)
            Z_orig = mapper.embedding_.copy()

            Z_syn = {}
            T_panel = {}
            for m in METHOD_ORDER:
                X_m, y_m = data[m]
                Z_syn[m] = mapper.transform(X_m[y_m == 2])
                X_shown = np.vstack([X_orig, X_m[y_m == 2]])
                Z_shown = np.vstack([Z_orig, Z_syn[m]])
                T_panel[m] = float(trustworthiness(X_shown, Z_shown, n_neighbors=5, metric='euclidean'))
                t_rows.append([ds_key, run, METHOD_LABELS[m], f'{T_panel[m]:.4f}'])

            draw_group(ds_key, run, y_orig, Z_orig, Z_syn, T_panel)

    with open(os.path.join(OUT_DIR, 'umap_trustworthiness.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'run', 'method', 'T5'])
        w.writerows(t_rows)

    print('完成。输出目录：', OUT_DIR)


def draw_group(ds_key, run, y_orig, Z_orig, Z_syn, T_panel):
    Z_all = np.vstack([Z_orig] + list(Z_syn.values()))
    xmin, xmax = Z_all[:, 0].min(), Z_all[:, 0].max()
    ymin, ymax = Z_all[:, 1].min(), Z_all[:, 1].max()
    span = max(xmax - xmin, ymax - ymin)
    pad = 0.06 * span
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = span / 2 + pad
    lim = (xc - half, xc + half)

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.0))
    axes = axes.ravel()

    Z_maj = Z_orig[y_orig == 0]
    Z_min = Z_orig[y_orig == 1]

    for ax, m in zip(axes, METHOD_ORDER):
        ax.scatter(Z_maj[:, 0], Z_maj[:, 1], c=COLORS['majority'], marker='o', s=14,
                   alpha=0.85, linewidths=0, label='Majority class')
        ax.scatter(Z_min[:, 0], Z_min[:, 1], c=COLORS['minority'], marker='o', s=20,
                   alpha=1.0, linewidths=0, label='Minority class')
        Zs = Z_syn[m]
        ax.scatter(Zs[:, 0], Zs[:, 1], c=COLORS['synthetic'], marker='o', s=24,
                   alpha=1.0, linewidths=0, label='Synthetic instance')

        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        # T(5) 放在顶部
        ax.text(0.5, 1.02, f'T(5)={T_panel[m]:.4f}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=13)

    fig.suptitle(f'{ds_key} (Run {run})', fontsize=16, fontweight='normal', y=0.99)

    handles = [Line2D([], [], linestyle='none', marker='o', color=COLORS['majority'],
                      label='Majority class'),
               Line2D([], [], linestyle='none', marker='o', color=COLORS['minority'],
                      label='Minority class'),
               Line2D([], [], linestyle='none', marker='o', color=COLORS['synthetic'],
                      label='Synthetic instance')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.955),
               ncols=3, frameon=False, fontsize=11, columnspacing=1.4, handletextpad=0.4)

    fig.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.04, wspace=0.06, hspace=0.10)
    fig.savefig(os.path.join(OUT_DIR, f'{ds_key}_run{run}_UMAP.png'), dpi=300, facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, f'{ds_key}_run{run}_UMAP.pdf'), dpi=300, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
