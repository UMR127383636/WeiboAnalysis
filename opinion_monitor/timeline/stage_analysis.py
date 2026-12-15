# -*- coding: utf-8 -*-
"""事件阶段检测：L2 最优分割、BIC 选择阶段数、bootstrap 评估边界稳定性。

最优分割（optimal partitioning）与 PELT 优化同一 L2 代价函数，周数只有几十条，
直接精确求解即可；阶段数不再硬编码为 4，而由 BIC 在候选范围内选择，
并用段内残差重抽样的 bootstrap 计算调整兰德指数（ARI）衡量变点稳定性。
"""
import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.metrics import adjusted_rand_score

from data_processing import describe_subset, load_topic_mapping
from settings import (
    LABELS,
    NEGATIVE_LABELS,
    RANDOM_SEED,
    STAGE_BOOTSTRAP,
    STAGE_BOOTSTRAP_CI,
    STAGE_K_MAX,
    STAGE_K_MIN,
    STAGE_MIN_WEEKS,
    STAGE_NAMES,
    STAGE_PRIOR_STRENGTH,
    TIMELINE_DIR,
)


def build_features(weekly):
    """特征为 log 发文量和收缩后的六类情绪占比，按列标准化。"""
    n = weekly["n_posts"].to_numpy(dtype=float)
    counts = weekly[LABELS].to_numpy(dtype=float) * n[:, None]
    prior = counts.sum(axis=0) / counts.sum()
    probabilities = (counts + STAGE_PRIOR_STRENGTH * prior) / (
        n[:, None] + STAGE_PRIOR_STRENGTH
    )
    x = np.column_stack([np.log1p(n), probabilities])
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def fit_bounds(x, n_stages):
    """精确最优分割，返回 [0, b1, ..., n] 形式的阶段边界。"""
    algorithm = rpt.Dynp(model="l2", min_size=STAGE_MIN_WEEKS, jump=1).fit(x)
    breaks = algorithm.predict(n_bkps=n_stages - 1)
    return [0] + [int(value) for value in breaks]


def segment_sse(x, bounds):
    total = 0.0
    for left, right in zip(bounds[:-1], bounds[1:]):
        segment = x[left:right]
        total += float(((segment - segment.mean(axis=0)) ** 2).sum())
    return total


def segment_labels(bounds, n_weeks):
    labels = np.zeros(n_weeks, dtype=int)
    for index, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        labels[left:right] = index
    return labels


def expanding_cv_error(x, n_stages, horizon=6, cuts=(24, 32, 40, 48)):
    """扩张窗口预测误差：用历史段均值预测未来 6 周，比较不同 K 的样本外表现。"""
    errors = []
    for cut in cuts:
        if cut < n_stages * STAGE_MIN_WEEKS:
            continue
        bounds = fit_bounds(x[:cut], n_stages)
        last_mean = x[bounds[-2]:bounds[-1]].mean(axis=0)
        target = x[cut:min(cut + horizon, len(x))]
        errors.append(((target - last_mean) ** 2).sum(axis=1))
    return float(np.concatenate(errors).mean()) if errors else np.nan


def _min_mean_gap(x, bounds):
    """相邻阶段均值的最小欧氏距离，衡量阶段之间的可分性。"""
    means = [x[left:right].mean(axis=0) for left, right in zip(bounds[:-1], bounds[1:])]
    return min(float(np.linalg.norm(a - b)) for a, b in zip(means[:-1], means[1:]))


def select_stage_count(weekly):
    """按 BIC 在 [STAGE_K_MIN, STAGE_K_MAX] 内选择阶段数，返回（K, 选择表, 特征矩阵, 边界）。"""
    x = build_features(weekly)
    n_weeks, n_features = x.shape
    max_stages = min(STAGE_K_MAX, n_weeks // STAGE_MIN_WEEKS)
    rows = []
    for n_stages in range(STAGE_K_MIN, max_stages + 1):
        bounds = fit_bounds(x, n_stages)
        sse = segment_sse(x, bounds)
        # 参数个数：K-1 个变点 + K×d 个段均值 + 1 个共同方差。
        parameters = (n_stages - 1) + n_stages * n_features + 1
        bic = n_weeks * np.log(sse / n_weeks) + parameters * np.log(n_weeks)
        rows.append({
            "n_stages": n_stages,
            "sse": sse,
            "bic": float(bic),
            "cv_mse": expanding_cv_error(x, n_stages),
            "min_mean_gap": _min_mean_gap(x, bounds),
        })
    table = pd.DataFrame(rows)
    table["delta_bic"] = table["bic"] - table["bic"].min()
    table["selected"] = table["n_stages"].eq(table["n_stages"].iloc[table["bic"].argmin()])
    best = int(table.loc[table["bic"].idxmin(), "n_stages"])
    return best, table, x, fit_bounds(x, best)


def bootstrap_stability(x, bounds, times=STAGE_BOOTSTRAP, seed=RANDOM_SEED):
    """段内残差重抽样后重复检测，ARI 越接近 1 说明边界越稳定。"""
    n_weeks = len(x)
    baseline = segment_labels(bounds, n_weeks)
    residuals = np.empty_like(x)
    means = {}
    for left, right in zip(bounds[:-1], bounds[1:]):
        segment = x[left:right]
        means[(left, right)] = segment.mean(axis=0)
        residuals[left:right] = segment - means[(left, right)]
    rng = np.random.default_rng(seed)
    n_stages = len(bounds) - 1
    scores = []
    for _ in range(times):
        simulated = np.empty_like(x)
        for left, right in zip(bounds[:-1], bounds[1:]):
            order = rng.permutation(np.arange(left, right))
            simulated[left:right] = means[(left, right)] + residuals[order]
        simulated_bounds = fit_bounds(simulated, n_stages)
        scores.append(adjusted_rand_score(baseline, segment_labels(simulated_bounds, n_weeks)))
    scores = np.asarray(scores, dtype=float)
    tail = (1 - STAGE_BOOTSTRAP_CI) / 2
    return {
        "n_stages": n_stages,
        "bootstrap": times,
        "ari_mean": float(scores.mean()),
        "ari_low": float(np.quantile(scores, tail)),
        "ari_high": float(np.quantile(scores, 1 - tail)),
    }


def detect_stage_bounds(weekly):
    _, _, _, bounds = select_stage_count(weekly)
    return bounds


def _level(values):
    """把阶段均值分为低/中/高三档（不足三档时退化为低/高），用于自动命名。"""
    values = np.asarray(values, dtype=float)
    order = np.argsort(np.argsort(values))
    if len(values) >= 3:
        level = np.clip((order * 3) // len(values), 0, 2)
        return np.array(["低", "中", "高"])[level]
    return np.array(["低", "高"])[(order > 0).astype(int)]


def _stage_names(stages):
    if len(stages) == len(STAGE_NAMES):
        return list(STAGE_NAMES)
    volume = _level(stages["mean_volume"].to_numpy(dtype=float))
    negative = _level(stages["negative_ratio"].to_numpy(dtype=float))
    return [
        f"阶段{i + 1}·{volume[i]}发文·{negative[i]}负向"
        for i in range(len(stages))
    ]


def _stage_table(df, weekly, documents, bounds):
    id_to_topic, topic_names = load_topic_mapping()
    n_stages = len(bounds) - 1
    rows = []
    for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
        start = weekly.index[left]
        end = weekly.index[right - 1] + pd.Timedelta(days=6)
        if i == 0:
            start = df["created_at"].min().normalize()
        if i == n_stages - 1:
            end = df["created_at"].max().normalize()
        indices = df.index[
            (df["created_at"] >= start) & (df["created_at"] < end + pd.Timedelta(days=1))
        ].to_numpy()
        subset = df.loc[indices]
        negative_ratio = subset["pred_label"].isin(NEGATIVE_LABELS).mean() if len(subset) else 0.0
        n_weeks = right - left
        rows.append({
            "stage_index": i + 1,
            "stage_name": "",
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
            "n_weeks": n_weeks,
            "n_posts": int(len(subset)),
            "mean_volume": float(len(subset) / n_weeks),
            "negative_ratio": float(negative_ratio),
            "dominant_topic": describe_subset(
                indices, df, documents, id_to_topic, topic_names
            ),
        })
    stages = pd.DataFrame(rows)
    stages["stage_name"] = _stage_names(stages)
    return stages


def build_stages(df, weekly, documents):
    n_stages, selection, x, bounds = select_stage_count(weekly)
    stability = bootstrap_stability(x, bounds)
    stages = _stage_table(df, weekly, documents, bounds)
    stages.to_csv(
        TIMELINE_DIR / "stages.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    selection.to_csv(
        TIMELINE_DIR / "stage_selection.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    stability_rows = [{"variant": "bic_selected", "selected_stages": n_stages, **stability}]
    # BIC 与滚动预测误差都不支持更多阶段时，另存事件时间线的四阶段划分供对照，
    # 该划分不作为统计结论，仅用于报告中的敏感性说明。
    if n_stages != len(STAGE_NAMES):
        alternative_bounds = fit_bounds(x, len(STAGE_NAMES))
        alternative = _stage_table(df, weekly, documents, alternative_bounds)
        alternative.to_csv(
            TIMELINE_DIR / "stages_k4_sensitivity.csv", index=False,
            encoding="utf-8", float_format="%.6f", lineterminator="\n"
        )
        alternative_stability = bootstrap_stability(x, alternative_bounds)
        stability_rows.append({
            "variant": "k4_sensitivity",
            "selected_stages": len(STAGE_NAMES),
            **alternative_stability,
        })
    pd.DataFrame(stability_rows).to_csv(
        TIMELINE_DIR / "stage_stability.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return stages, n_stages, stability
