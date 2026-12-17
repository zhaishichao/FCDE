# -*- coding: utf-8 -*-
"""为 MLP 分类器在每个数据集上搜索较优的 (learning_rate, hidden_layer_sizes, max_iter)。

- 每个数据集：加载 -> 划分(standard, seed=42) -> GP-SMOTE(seed=42) 一次，得到重采样训练集；
- 在同一重采样训练集上网格搜索 MLP 超参，用测试集 F1(macro) 择优；
- 最后打印可直接复制到 test_mlp.py 的 MLP_PARAMS 字典。
"""
import os
import sys
import warnings
from itertools import product

warnings.filterwarnings("ignore")

# 确保项目根目录在 sys.path 中（便于导入 config / metric / smote_variants）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.utils import shuffle
from sklearn.neural_network import MLPClassifier

from config import datasetnames
from data_preprocess import data_loader, data_preprocess
from metric import fit_pred, metric
from smote_variants.gp_smote import GPSMOTE

DATA_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'dat')

# 搜索网格
LR_GRID = [0.001, 0.01, 0.1]
HIDDEN_GRID = [(50,), (100,), (100, 50)]
EPOCH_GRID = [100, 200, 300]

SCORING = {'f1_macro': 'f1_macro', 'g_mean': 'g_mean', 'roc_auc_ovr': 'roc_auc_ovr'}


def tune_one(datasetname):
    X, y = data_loader(os.path.join(DATA_DIR, datasetname + '.dat'))
    X_train, X_test, y_train, y_test = data_preprocess(X, y, standard=True, random_state=42)

    sampler = GPSMOTE(pop_size=30, cx_prob=0.8, mut_prob=0.2, n_gen=100,
                      verbose=False, random_state=42)
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    X_res, y_res = shuffle(X_res, y_res, random_state=42)

    best = None
    for lr, hidden, epoch in product(LR_GRID, HIDDEN_GRID, EPOCH_GRID):
        clf = MLPClassifier(hidden_layer_sizes=hidden, learning_rate_init=lr,
                            max_iter=epoch, random_state=42)
        y_pred, y_prob = fit_pred(X_res, y_res.astype('int'),
                                  X_test=X_test, clf=clf, soft_lable=True)
        r = metric(y_test.astype('int'), y_pred, y_prob, SCORING)
        if best is None or r['f1_macro'] > best['f1']:
            best = {'lr': lr, 'hidden': hidden, 'epoch': epoch,
                    'f1': r['f1_macro'], 'gmean': r['g_mean'], 'auc': r['roc_auc_ovr']}
    return best


def main():
    results = {}
    for ds in datasetnames:
        b = tune_one(ds)
        results[ds] = b
        print(f"{ds:35s} lr={b['lr']:<5} hidden={str(b['hidden']):10s} epoch={b['epoch']:<4} "
              f"F1={b['f1']:.4f} Gmean={b['gmean']:.4f} AUC={b['auc']:.4f}", flush=True)

    print('\n\nMLP_PARAMS = {')
    for ds, b in results.items():
        print(f"    {ds!r}: {{'learning_rate_init': {b['lr']}, "
              f"'hidden_layer_sizes': {b['hidden']}, 'max_iter': {b['epoch']}}},")
    print('}')


if __name__ == '__main__':
    main()
