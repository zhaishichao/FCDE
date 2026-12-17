import os
import pandas as pd
from sklearn.utils import shuffle
from sklearn import clone
import warnings

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from metric import fit_pred, metric
from data_preprocess import data_loader, data_preprocess
from config import file_path, columns_dataset, columns_datasets, scoring
from smote_variants.blind_smote import BlindSMOTE
from smote_variants.mtgp_smote.mtgp_smote import MTGPSMOTESampler
from smote_variants.dg_smote import DGSMOTE
from smote_variants.gp_smote import GPSMOTE
from smote_variants.gp_smote_single_obj import GPSMOTESingleObj

warnings.filterwarnings("ignore")


def create_clf(i, clf_type, clf_params=None):
    """根据类型字符串创建分类器。

    Parameters
    ----------
    i : int, 迭代序号，用于设置 random_state
    clf_type : {'knn', 'dt', 'svm', 'nb', 'rf', 'mlp'}
    clf_params : dict or None, 分类器超参数（mlp 用于按数据集调参）
    """
    clf_params = clf_params or {}
    if clf_type == 'knn':
        return KNeighborsClassifier()
    elif clf_type == 'dt':
        return DecisionTreeClassifier(random_state=42 + i)
    elif clf_type == 'svm':
        return SVC(kernel='linear', C=1.0, probability=True, random_state=42 + i)
    elif clf_type == 'nb':
        return GaussianNB()
    elif clf_type == 'rf':
        return RandomForestClassifier(random_state=42 + i, n_estimators=50)
    elif clf_type == 'mlp':
        return MLPClassifier(
            hidden_layer_sizes=tuple(clf_params.get('hidden_layer_sizes', (100,))),
            learning_rate_init=clf_params.get('learning_rate_init', 0.001),
            max_iter=clf_params.get('max_iter', 200),
            random_state=42 + i,
        )
    raise ValueError(f"Unknown classifier type: {clf_type}")


def create_sampler(i, sampler_type, clf_type=None, sampler_params=None):
    """根据类型字符串创建 SMOTE 采样器。

    Parameters
    ----------
    i : int, 迭代序号（随机种子使用 42 + i）
    sampler_type : {'bs', 'mtgp', 'dg', 'gp', 'gp_so'}
        bs: BlindSMOTE, mtgp: MTGPSMOTESampler, dg: DGSMOTE, gp: GPSMOTE,
        gp_so: GPSMOTESingleObj（单目标变体，保留目标由 keep_objective 指定）
    clf_type : str or None
        分类器类型，仅 BlindSMOTE 需要（其内部使用分类器评估适应度）。
    sampler_params : dict or None
        采样器超参数（键为对应采样器 __init__ 的参数名）。
        未提供的键使用下方默认值。
        - bs   : pop_size=30, n_gen=30
        - mtgp : pop_size=30, n_generations=100, cx_rate=0.7,
                 mut_rate=0.3, tournament_k=3, max_depth=4
        - dg   : pop_size=30, cx_prob=0.8, mut_prob=0.2, n_gen=100, verbose=False
        - gp   : pop_size=30, cx_prob=0.8, mut_prob=0.2, n_gen=100,
                 verbose=False, remove_constraints=()
        - gp_so: 同 gp，额外 keep_objective=1（保留目标编号，1 或 2）
    """
    p = sampler_params or {}

    if sampler_type == 'bs':
        return BlindSMOTE(
            pop_size=p.get('pop_size', 30),
            n_gen=p.get('n_gen', 30),
            classifier=create_clf(i, clf_type),
            random_state=42 + i)

    if sampler_type == 'mtgp':
        return MTGPSMOTESampler(
            pop_size=p.get('pop_size', 30),
            n_generations=p.get('n_generations', 100),
            cx_rate=p.get('cx_rate', 0.7),
            mut_rate=p.get('mut_rate', 0.3),
            tournament_k=p.get('tournament_k', 3),
            max_depth=p.get('max_depth', 4),
            random_state=42 + i)

    if sampler_type == 'dg':
        return DGSMOTE(
            pop_size=p.get('pop_size', 30),
            cx_prob=p.get('cx_prob', 0.8),
            mut_prob=p.get('mut_prob', 0.2),
            n_gen=p.get('n_gen', 100),
            verbose=p.get('verbose', False),
            random_state=42 + i)

    if sampler_type == 'gp':
        return GPSMOTE(
            pop_size=p.get('pop_size', 30),
            cx_prob=p.get('cx_prob', 0.8),
            mut_prob=p.get('mut_prob', 0.2),
            n_gen=p.get('n_gen', 100),
            verbose=p.get('verbose', False),
            remove_constraints=p.get('remove_constraints', ()),
            random_state=42 + i)

    if sampler_type == 'gp_so':
        return GPSMOTESingleObj(
            pop_size=p.get('pop_size', 30),
            cx_prob=p.get('cx_prob', 0.8),
            mut_prob=p.get('mut_prob', 0.2),
            n_gen=p.get('n_gen', 100),
            verbose=p.get('verbose', False),
            remove_constraints=p.get('remove_constraints', ()),
            keep_objective=p.get('keep_objective', 1),
            random_state=42 + i)

    raise ValueError(f"Unknown sampler type: {sampler_type}")


def run_experiment(clf_type, sampler_type, dataset_names, n_runs, sampler_params=None,
                   variant=None, clf_params=None):
    """运行 SMOTE 过采样实验，遍历数据集并评估分类性能。

    save_path、mean_filename 由 clf_type、sampler_type 与 variant 自动推导，
    无需手动指定。

    Parameters
    ----------
    clf_type : {'knn', 'dt', 'svm', 'nb', 'rf', 'mlp'}, 分类器类型
    sampler_type : {'bs', 'mtgp', 'dg', 'gp', 'gp_so', 'none'}, 采样器类型
        'none' 表示不做任何过采样（原始数据的对照实验）
    dataset_names : list, 数据集名称列表
    n_runs : int, 重复运行次数
    sampler_params : dict or None, 采样器超参数（见 create_sampler）
    clf_params : dict or None, 数据集名 -> 分类器超参数字典（mlp 按数据集调参时使用）
    variant : str or None, 消融变种名称（如 're_g1'、'keep_obj1'）
        用于区分同一采样器下的不同消融变种，保存到单独子目录
        ../results/{sampler_type}/{variant}/{clf_type}/；
        None（默认）表示无变种，保存到 ../results/{sampler_type}/{clf_type}/。
    """
    if variant:
        save_path = f'../results/{sampler_type}/{variant}/{clf_type}/'
    else:
        save_path = f'../results/{sampler_type}/{clf_type}/'
    mean_filename = f'mean_{sampler_type}.csv'
    os.makedirs(save_path, exist_ok=True)

    df_mean = pd.DataFrame(columns=columns_datasets)

    print('########\t 开始执行！\t########')

    for index, datasetname in enumerate(dataset_names):
        df_run = pd.DataFrame(columns=columns_dataset)

        print('##########\t', '正在处理：', datasetname, '\t##########')
        X, y = data_loader(file_path + datasetname + '.dat')
        num_instances, num_features = X.shape

        for i in range(n_runs):
            clf = create_clf(i, clf_type, (clf_params or {}).get(datasetname))
            X_train, X_test, y_train, y_test = data_preprocess(
                X, y, standard=True, random_state=42 + i)

            if sampler_type == 'none':
                X_res, y_res = X_train, y_train
            else:
                sampler = create_sampler(i, sampler_type, clf_type, sampler_params)
                X_res, y_res = sampler.fit_resample(X_train, y_train)
            X_shuffled, y_shuffled = shuffle(X_res, y_res, random_state=42 + i)

            y_pred, y_prob = fit_pred(
                X_shuffled, y_shuffled.astype('int'),
                X_test=X_test, clf=clone(clf), soft_lable=True)
            result = metric(y_test.astype('int'), y_pred, y_prob, scoring)

            df_run.loc[i] = [result['f1_macro'], result['g_mean'], result['roc_auc_ovr']]

        df_mean.loc[index] = [
            datasetname, num_instances, num_features,
            df_run['F-measure'].mean(),
            df_run['G-mean'].mean(),
            df_run['AUC'].mean()
        ]

        df_run.to_csv(os.path.join(save_path, datasetname + '.csv'),
                      encoding='utf_8_sig', index=False)
        df_mean.to_csv(os.path.join(save_path, mean_filename),
                       encoding='utf_8_sig', index=False)

    print('########\t 结束执行！\t########')
