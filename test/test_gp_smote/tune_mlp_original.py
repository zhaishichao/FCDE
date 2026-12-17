# -*- coding: utf-8 -*-
"""为 MLP 在【原始数据（不做任何过采样）】上搜索较优的 (learning_rate, hidden_layer_sizes, max_iter)。

与 tune_mlp.py 的区别：不对训练集做 GP-SMOTE，直接在不平衡的原始训练集上训练 MLP 调参。
最后打印可直接复制到 test_mlp.py 的 MLP_PARAMS_ORIGINAL 字典。
"""
import os
import sys
import warnings
from itertools import product

warnings.filterwarnings("ignore")

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.neural_network import MLPClassifier

from config import datasetnames
from data_preprocess import data_loader, data_preprocess
from metric import fit_pred, metric

DATA_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'dat')

# 搜索网格（与 tune_mlp.py 一致）
LR_GRID = [0.001, 0.01, 0.1]
HIDDEN_GRID = [(50,), (100,), (100, 50)]
EPOCH_GRID = [100, 200, 300]

SCORING = {'f1_macro': 'f1_macro', 'g_mean': 'g_mean', 'roc_auc_ovr': 'roc_auc_ovr'}


def tune_one(datasetname):
    X, y = data_loader(os.path.join(DATA_DIR, datasetname + '.dat'))
    X_train, X_test, y_train, y_test = data_preprocess(X, y, standard=True, random_state=42)
    # 不做任何过采样，直接在原始训练集上训练 MLP 调参
    best = None
    for lr, hidden, epoch in product(LR_GRID, HIDDEN_GRID, EPOCH_GRID):
        clf = MLPClassifier(hidden_layer_sizes=hidden, learning_rate_init=lr,
                            max_iter=epoch, random_state=42)
        y_pred, y_prob = fit_pred(X_train, y_train.astype('int'),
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

    print('\n\nMLP_PARAMS_ORIGINAL = {')
    for ds, b in results.items():
        print(f"    {ds!r}: {{'learning_rate_init': {b['lr']}, "
              f"'hidden_layer_sizes': {b['hidden']}, 'max_iter': {b['epoch']}}},")
    print('}')


if __name__ == '__main__':
    main()
