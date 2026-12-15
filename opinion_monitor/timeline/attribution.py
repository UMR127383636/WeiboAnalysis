# -*- coding: utf-8 -*-
"""预警周用词归因：带信息 Dirichlet 先验的对数比（Monroe, Colaresi & Quinn, 2008）。

把“当周词频”与“其余样本词频”视为两个语料，用背景词频构造先验强度，
避免低频词因少量出现被误判为特征词；按 z 值排序输出驱动词。
"""
import numpy as np

from settings import DRIVER_MIN_COUNT, DRIVER_PRIOR, DRIVER_TOP_N


def log_odds_drivers(alert_counts, base_counts, top_n=DRIVER_TOP_N,
                     min_count=DRIVER_MIN_COUNT, prior=DRIVER_PRIOR):
    """返回 [(词, z, 对数比)]，按 z 从大到小排序。

    alert_counts 为当周词频 Counter，base_counts 为同口径的背景词频 Counter
    （已扣除当周），两者都是“出现该词的微博数”。
    """
    alert_total = sum(alert_counts.values())
    base_total = sum(base_counts.values())
    if not alert_total or not base_total:
        return []
    words = [
        word for word, count in alert_counts.items()
        if count >= min_count and base_counts.get(word, 0) > 0
    ]
    if not words:
        return []
    a = np.array([alert_counts[word] for word in words], dtype=float)
    b = np.array([base_counts[word] for word in words], dtype=float)
    # 先验：alpha_i = prior * 背景语料中的相对频率，alpha_0 = sum(alpha_i)。
    alpha = prior * (b / base_total)
    alpha0 = alpha.sum()
    log_odds = np.log((a + alpha) / (alert_total + alpha0 - a - alpha)) - np.log(
        (b + alpha) / (base_total + alpha0 - b - alpha)
    )
    variance = (
        1.0 / (a + alpha)
        + 1.0 / (alert_total + alpha0 - a - alpha)
        + 1.0 / (b + alpha)
        + 1.0 / (base_total + alpha0 - b - alpha)
    )
    z_scores = log_odds / np.sqrt(variance)
    order = np.argsort(-z_scores)[:top_n]
    return [(words[i], float(z_scores[i]), float(log_odds[i])) for i in order]


def format_drivers(drivers):
    """拆成便于 CSV 与界面展示的两列：词表与 z 值。"""
    words = "、".join(word for word, _, _ in drivers)
    scores = ";".join(f"{z:.2f}" for _, z, _ in drivers)
    return words, scores
