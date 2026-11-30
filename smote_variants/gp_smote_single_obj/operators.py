"""GP-SMOTE（单目标变体）的遗传算子与选择操作。

与 gp_smote.operators 的差异：亲本选择与环境选择仅根据保留的目标
（obj_index，0 基索引）进行，忽略另一个目标，从而模拟"去除单个目标"。
"""

import random

from deap import tools


def sel_best_single_obj(individuals, k, obj_index=0):
    """单目标环境选择：按保留目标 obj_index 降序取前 k 个个体。

    对应 gp_smote 中的 selNSGA2（非支配排序 + 拥挤距离）；
    单目标情形退化为按该目标直接排序。
    """
    return sorted(individuals,
                  key=lambda ind: ind.fitness.values[obj_index],
                  reverse=True)[:k]


def _pick_by_obj(a, b, obj_index):
    """在两个个体中按保留目标 obj_index 择优；相等时随机选取。"""
    if a.fitness.values[obj_index] > b.fitness.values[obj_index]:
        return a
    if b.fitness.values[obj_index] > a.fitness.values[obj_index]:
        return b
    return a if random.random() <= 0.5 else b


def selTournament_cv_single_obj(individuals, k, obj_index=0):
    """约束感知 + 单目标锦标赛选择，选 k 个个体。

    对应 gp_smote 的 selTournament_cv，但可行个体之间按保留目标择优。
    """
    chosen = []
    while len(chosen) < k:
        aspirants = tools.selRandom(individuals, 2)
        a, b = aspirants[0], aspirants[1]
        if a.fitness.cv == 0 and b.fitness.cv > 0:
            chosen.append(a)
        elif a.fitness.cv > 0 and b.fitness.cv == 0:
            chosen.append(b)
        elif a.fitness.cv > 0 and b.fitness.cv > 0:
            chosen.append(a if a.fitness.cv <= b.fitness.cv else b)
        else:
            chosen.append(_pick_by_obj(a, b, obj_index))
        if len(chosen) > 1 and str(chosen[-1]) == str(chosen[-2]):
            chosen.pop()
    return chosen


def selTournament_single_obj(individuals, k, obj_index=0):
    """纯单目标锦标赛选择，选 k 个个体。

    对应 gp_smote 的 selTournament_domination（Pareto 支配 + 拥挤距离），
    单目标情形退化为按保留目标直接比较。
    """
    chosen = []
    while len(chosen) < k:
        aspirants = tools.selRandom(individuals, 2)
        chosen.append(_pick_by_obj(aspirants[0], aspirants[1], obj_index))
    return chosen


def remove_duplicate_individuals(individuals):
    """按个体的字符串表示去重。"""
    seen = set()
    result = []
    for ind in individuals:
        key = str(ind)
        if key not in seen:
            seen.add(key)
            result.append(ind)
    return result
