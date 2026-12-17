# -*- coding: utf-8 -*-
"""MLP 分类器按数据集调参结果（共享模块）。

- MLP_PARAMS_RESAMPLED：在 GP-SMOTE 过采样后的样本上调参得到（tune_mlp.py）
- MLP_PARAMS_ORIGINAL：  在原始数据（不做任何过采样）上调参得到（tune_mlp_original.py）

每个数据集对应 {'learning_rate_init', 'hidden_layer_sizes', 'max_iter'}。
"""

MLP_PARAMS_RESAMPLED = {
    'australian': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'heart': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'spambase': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'wdbc': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'wisconsin': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'pima': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100, 50), 'max_iter': 200},
    'iris0': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'glass0': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'german': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'phoneme': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100, 50), 'max_iter': 200},
    'yeast1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'vehicle2': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'ecoli1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 300},
    'appendicitis': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'new-thyroid1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'ecoli2': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'segment0': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'yeast-0-2-5-6-vs-3-7-8-9': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'led7digit-0-2-4-5-6-7-8-9-vs-1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 300},
    'cleveland-0-vs-4': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'yeast-1-vs-7': {'learning_rate_init': 0.1, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'shuttle-6-vs-2-3': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'yeast-2-vs-8': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'winequality-red-8-vs-6-7': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100,), 'max_iter': 200},
    'shuttle-2-vs-5': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
}

MLP_PARAMS_ORIGINAL = {
    'australian': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'heart': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'spambase': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'wdbc': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'wisconsin': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100, 50), 'max_iter': 100},
    'pima': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'iris0': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'glass0': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100, 50), 'max_iter': 100},
    'german': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 300},
    'phoneme': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (100, 50), 'max_iter': 200},
    'yeast1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'vehicle2': {'learning_rate_init': 0.1, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'ecoli1': {'learning_rate_init': 0.1, 'hidden_layer_sizes': (100, 50), 'max_iter': 100},
    'appendicitis': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'new-thyroid1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100, 50), 'max_iter': 100},
    'ecoli2': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 200},
    'segment0': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'yeast-0-2-5-6-vs-3-7-8-9': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100, 50), 'max_iter': 100},
    'led7digit-0-2-4-5-6-7-8-9-vs-1': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'cleveland-0-vs-4': {'learning_rate_init': 0.1, 'hidden_layer_sizes': (100,), 'max_iter': 100},
    'yeast-1-vs-7': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (100,), 'max_iter': 300},
    'shuttle-6-vs-2-3': {'learning_rate_init': 0.01, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'yeast-2-vs-8': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'winequality-red-8-vs-6-7': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
    'shuttle-2-vs-5': {'learning_rate_init': 0.001, 'hidden_layer_sizes': (50,), 'max_iter': 100},
}
