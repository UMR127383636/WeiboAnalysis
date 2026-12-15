# -*- coding: utf-8 -*-
"""周级舆情预警：六类情绪独立监测 + 情绪结构 + 主导情绪切换。

早期版本只把六类情绪合并成一条负向占比，愤怒、恐惧、悲伤同涨同跌时无法区分，
也看不到“快乐骤降”“惊奇突增”“中性坍塌”这类结构性变化。本模块改为：

1. 六类情绪占比各自建基线，逐类做稳健 z + EWMA/CUSUM 控制图（Roberts, 1959; Page, 1954）；
2. 用归一化香农熵度量情绪分布是否收敛，监测“意见极化”（Cleveland et al., 1990 的 STL
   去季节做法同样用于每条指标）；
3. 主导情绪（当周占比最高的情绪）发生持续性切换时单独报警；
4. 全部周 × 指标的同时检验做 Benjamini-Hochberg 校正（Benjamini & Hochberg, 1995），
   比例型指标给出 Wilson 置信区间（Wilson, 1927）；
5. 同一周多类情绪同时偏离时升级严重度，区分“单情绪波动”与“整体情绪转向”。
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.seasonal import STL

from attribution import format_drivers, log_odds_drivers
from data_processing import describe_subset, load_topic_mapping, representative_samples
from settings import (
    ALERT_MIN_HISTORY,
    ALERT_MIN_POSTS,
    ALERT_QUANTILE,
    ALERT_WINDOW,
    BH_ALPHA,
    BREADTH_HIGH,
    BREADTH_MEDIUM,
    CUSUM_LIMIT,
    CUSUM_SLACK,
    DOMINANT_PERSIST_WEEKS,
    DOMINANT_SHIFT_MARGIN,
    EMOTION_MIN_Z,
    EWMA_LAMBDA,
    EWMA_LIMIT,
    LABELS,
    NEGATIVE_LABELS,
    STL_PERIOD,
    TIMELINE_DIR,
    WILSON_Z,
)

ALERT_COLUMNS = [
    "date", "alert_type", "indicator", "value", "threshold", "z_score",
    "ewma_z", "cusum", "p_value", "q_value", "severity", "source",
    "wilson_low", "wilson_high", "n_posts", "dominant", "breadth",
    "related_topic", "drivers", "driver_z", "sample_id",
]


def _mad_scale(values):
    median = np.median(values)
    return 1.4826 * np.median(np.abs(values - median))


def _seasonal_adjust(series):
    """STL 去季节；缺测周先以序列中位数占位再分解，避免 0/100% 的极端值污染季节项。"""
    values = series.to_numpy(dtype=float)
    missing = ~np.isfinite(values)
    if missing.any():
        filled = series.fillna(series.median()).to_numpy(dtype=float)
    else:
        filled = values
    if len(values) >= 2 * STL_PERIOD + 1 and np.isfinite(filled).all():
        result = STL(filled, period=STL_PERIOD, robust=True).fit()
        adjusted = pd.Series(filled - result.seasonal, index=series.index)
        adjusted[missing] = np.nan
        return adjusted, pd.Series(result.trend, index=series.index)
    trend = series.rolling(3, center=True, min_periods=1).mean()
    return series.copy(), trend


def _robust_z(adjusted, window, min_history):
    """相对前若干周中位数、按 MAD 标准化的稳健 z 值。"""
    history = adjusted.shift(1).rolling(window, min_periods=min_history)
    median = history.median()
    scale = history.apply(_mad_scale, raw=True)
    fallback = history.std()
    scale = scale.where(scale > 0, fallback).replace(0, np.nan)
    return (adjusted - median) / scale


def _ewma_z(z_scores):
    """EWMA 控制图：平滑后的标准化值，零假设下标准差为 sqrt(λ/(2-λ))。"""
    output = np.zeros(len(z_scores))
    state = 0.0
    for i, value in enumerate(z_scores.to_numpy(dtype=float)):
        if np.isfinite(value):
            state = EWMA_LAMBDA * value + (1 - EWMA_LAMBDA) * state
        output[i] = state
    return pd.Series(output, index=z_scores.index)


def _cusum_z(z_scores):
    """单侧（向上）CUSUM：累积超过松弛量 k 的正偏差。"""
    output = np.zeros(len(z_scores))
    state = 0.0
    for i, value in enumerate(z_scores.to_numpy(dtype=float)):
        if np.isfinite(value):
            state = max(0.0, state + value - CUSUM_SLACK)
        output[i] = state
    return pd.Series(output, index=z_scores.index)


def _wilson_interval(successes, total, z=WILSON_Z):
    if total <= 0:
        return np.nan, np.nan
    phat = successes / total
    denominator = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denominator
    half = z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _benjamini_hochberg(p_values):
    """输入一维 p 值数组（可含 NaN），返回同长度 q 值。"""
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full_like(p_values, np.nan)
    mask = np.isfinite(p_values)
    values = p_values[mask]
    if not len(values):
        return q_values
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty(len(values))
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    q_values[mask] = restored
    return q_values


def _emotion_structure(weekly):
    """返回（归一化香农熵，主导情绪）；熵越低说明情绪越集中、意见越极化。"""
    values = np.clip(weekly[LABELS].to_numpy(dtype=float), 0.0, None)
    totals = values.sum(axis=1, keepdims=True)
    probs = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    terms = np.where(probs > 0, probs * np.log(np.where(probs > 0, probs, 1.0)), 0.0)
    entropy = -terms.sum(axis=1) / np.log(len(LABELS))
    # 空周没有情绪分布，熵与主导情绪都应留空，避免被当成“极度极化”。
    empty = totals.ravel() <= 0
    entropy = np.where(empty, np.nan, entropy)
    dominant = np.asarray(LABELS, dtype=object)[values.argmax(axis=1)]
    dominant = np.where(empty, None, dominant)
    return entropy, dominant


def _indicator_frame(weekly):
    """把六类情绪占比与极化度整理成与指标同名的列，供统一基线流程复用。"""
    work = weekly.copy()
    # 样本量过低的周占比失真，直接置空，既不进基线也不触发预警。
    low_support = weekly["n_posts"].to_numpy(dtype=float) < ALERT_MIN_POSTS
    for label in LABELS:
        column = work[label].to_numpy(dtype=float, copy=True)
        column[low_support] = np.nan
        work[f"{label}_ratio"] = column
    negative = work["negative_ratio"].to_numpy(dtype=float, copy=True)
    negative[low_support] = np.nan
    work["negative_ratio"] = negative
    entropy, dominant = _emotion_structure(weekly)
    work["emotion_polarization"] = np.where(low_support, np.nan, 1.0 - entropy)
    work["dominant_label"] = pd.Series(
        np.where(low_support, None, dominant), index=weekly.index, dtype=object
    )
    return work


def _indicator_specs():
    """（列名，预警类型，取值类型）三元组；取值类型决定阈值与格式化口径。"""
    specs = [
        ("n_posts", "weekly_volume", "count"),
        ("negative_ratio", "negative_emotion", "ratio"),
    ]
    specs += [(f"{label}_ratio", f"emotion_{label}", "ratio") for label in LABELS]
    specs.append(("emotion_polarization", "emotion_structure", "ratio"))
    return specs


def _severity_from_q(q_value):
    if np.isfinite(q_value) and q_value <= 0.01:
        return "high"
    if np.isfinite(q_value) and q_value <= BH_ALPHA:
        return "medium"
    return "low"


def _escalate(severity, breadth):
    """同周多类情绪同时偏离时上调严重度，避免把系统性转向记成单点波动。"""
    if breadth >= BREADTH_HIGH and severity != "high":
        return "high"
    if breadth >= BREADTH_MEDIUM and severity == "low":
        return "medium"
    return severity


def detect_alerts(df, weekly, documents=None, window=ALERT_WINDOW,
                  min_history=ALERT_MIN_HISTORY, quantile=ALERT_QUANTILE):
    """返回（预警表，周级控制量历史表）；不写文件，供脚本与界面共用。"""
    work = _indicator_frame(weekly)
    specs = _indicator_specs()
    history = pd.DataFrame(index=weekly.index)
    for indicator, _, _ in specs:
        series = work[indicator].astype(float)
        adjusted, trend = _seasonal_adjust(series)
        z_scores = _robust_z(adjusted, window, min_history)
        history[indicator] = series.shift(1).rolling(
            window, min_periods=min_history
        ).quantile(quantile)
        history[f"adjusted_{indicator}"] = adjusted
        history[f"trend_{indicator}"] = trend
        history[f"z_{indicator}"] = z_scores
        history[f"ewma_{indicator}"] = _ewma_z(z_scores)
        history[f"cusum_{indicator}"] = _cusum_z(z_scores)
        # 稳健 z 近似服从标准正态，用单侧上尾概率作为检验 p 值。
        history[f"p_{indicator}"] = pd.Series(
            norm.sf(z_scores.to_numpy(dtype=float)), index=weekly.index
        )
    # 同一批检验（全部周 × 全部指标）统一做 BH 校正，避免逐周比较的假阳性累积。
    p_columns = [f"p_{indicator}" for indicator, _, _ in specs]
    p_matrix = history[p_columns].to_numpy(dtype=float)
    q_values = _benjamini_hochberg(p_matrix.ravel()).reshape(p_matrix.shape)
    for column, (indicator, _, _) in enumerate(specs):
        history[f"q_{indicator}"] = q_values[:, column]

    # 当周五类情绪同时偏离的类数，用于严重度升级与表格展示。
    emotion_z = pd.DataFrame(
        {label: history[f"z_{label}_ratio"] for label in LABELS}, index=weekly.index
    )
    breadth = (emotion_z >= EMOTION_MIN_Z).sum(axis=1)
    history["dominant"] = work["dominant_label"]
    history["breadth"] = breadth
    history["emotion_entropy"] = 1.0 - work["emotion_polarization"]

    week_groups = {week: group.index.to_numpy() for week, group in df.groupby("week_start")}
    week_counts, corpus_counts = {}, Counter()
    week_label_counts, label_corpus = {}, {label: Counter() for label in LABELS}
    if documents is not None:
        for week, positions in week_groups.items():
            counter = Counter()
            for position in positions:
                counter.update(documents[position])
            week_counts[week] = counter
            corpus_counts.update(counter)
        for (week, label), group in df.groupby(["week_start", "pred_label"]):
            if week not in week_groups:
                continue
            counter = Counter()
            for position in group.index.to_numpy():
                counter.update(documents[position])
            week_label_counts[(week, label)] = counter
            label_corpus[label].update(counter)

    support = weekly["n_posts"].shift(1).rolling(
        window, min_periods=min_history
    ).median() * 0.5
    id_to_topic, topic_names = load_topic_mapping()
    ewma_limit = EWMA_LIMIT * np.sqrt(EWMA_LAMBDA / (2 - EWMA_LAMBDA))
    labels_array = df["pred_label"].to_numpy()
    rows = []
    for week in weekly.index:
        if week not in week_groups or pd.isna(support.loc[week]):
            continue
        if weekly.at[week, "n_posts"] < support.loc[week]:
            continue
        if weekly.at[week, "n_posts"] < ALERT_MIN_POSTS:
            continue
        n_posts = int(weekly.at[week, "n_posts"])
        week_breadth = int(breadth.loc[week])
        week_dominant = str(work.at[week, "dominant_label"])
        for indicator, alert_type, kind in specs:
            value = float(work.at[week, indicator])
            if not np.isfinite(value):
                continue
            threshold = history.at[week, indicator]
            if pd.isna(threshold):
                continue
            z_score = history.at[week, f"z_{indicator}"]
            ewma_z = history.at[week, f"ewma_{indicator}"]
            cusum = history.at[week, f"cusum_{indicator}"]
            p_value = history.at[week, f"p_{indicator}"]
            q_value = history.at[week, f"q_{indicator}"]
            # 占比类指标除越过分位阈值外，还要求稳健 z 达标，避免小占比的正常抖动。
            quantile_hit = bool(
                value > threshold
                and (kind == "count" or (np.isfinite(z_score) and z_score >= EMOTION_MIN_Z))
            )
            control_hit = bool(
                np.isfinite(q_value) and q_value <= BH_ALPHA
                and (ewma_z > ewma_limit or cusum > CUSUM_LIMIT)
            )
            if not (quantile_hit or control_hit):
                continue
            sources = []
            if quantile_hit:
                sources.append("quantile")
            if np.isfinite(ewma_z) and ewma_z > ewma_limit:
                sources.append("ewma")
            if np.isfinite(cusum) and cusum > CUSUM_LIMIT:
                sources.append("cusum")
            severity = _escalate(_severity_from_q(q_value), week_breadth)

            positions = week_groups[week]
            label = indicator[: -len("_ratio")] if indicator.endswith("_ratio") else None
            if label in LABELS:
                # 单类情绪预警只看该情绪的帖子，归因更聚焦。
                positions_for_topic = positions[labels_array[positions] == label]
                counter = week_label_counts.get((week, label), Counter())
                base_counts = label_corpus[label].copy()
                base_counts.subtract(counter)
                wilson_low, wilson_high = _wilson_interval(value * n_posts, n_posts)
            elif indicator == "negative_ratio":
                positions_for_topic = positions[np.isin(labels_array[positions], NEGATIVE_LABELS)]
                counter = week_counts.get(week, Counter())
                base_counts = corpus_counts.copy()
                base_counts.subtract(counter)
                wilson_low, wilson_high = _wilson_interval(value * n_posts, n_posts)
            elif indicator == "emotion_polarization":
                positions_for_topic = positions
                counter = week_counts.get(week, Counter())
                base_counts = corpus_counts.copy()
                base_counts.subtract(counter)
                wilson_low, wilson_high = np.nan, np.nan
            else:
                positions_for_topic = positions
                counter = week_counts.get(week, Counter())
                base_counts = corpus_counts.copy()
                base_counts.subtract(counter)
                wilson_low, wilson_high = np.nan, np.nan
            if len(positions_for_topic) == 0:
                positions_for_topic = positions

            drivers = ""
            driver_scores = ""
            if documents is not None and counter:
                found = log_odds_drivers(counter, base_counts)
                drivers, driver_scores = format_drivers(found)

            rows.append({
                "date": week.strftime("%Y-%m-%d"),
                "alert_type": alert_type,
                "indicator": indicator,
                "value": value,
                "threshold": float(threshold),
                "z_score": float(z_score) if np.isfinite(z_score) else np.nan,
                "ewma_z": float(ewma_z) if np.isfinite(ewma_z) else np.nan,
                "cusum": float(cusum) if np.isfinite(cusum) else np.nan,
                "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                "q_value": float(q_value) if np.isfinite(q_value) else np.nan,
                "severity": severity,
                "source": "+".join(sources),
                "wilson_low": wilson_low,
                "wilson_high": wilson_high,
                "n_posts": n_posts,
                "dominant": week_dominant,
                "breadth": week_breadth,
                "related_topic": describe_subset(
                    positions_for_topic, df, documents, id_to_topic, topic_names
                ) if documents is not None else "高频词：无",
                "drivers": drivers,
                "driver_z": driver_scores,
                "sample_id": representative_samples(df, positions_for_topic, False),
            })

    rows.extend(_dominant_shift_rows(
        df, weekly, work, history, support, week_groups, week_label_counts,
        label_corpus, breadth, documents, id_to_topic, topic_names,
    ))
    alerts = pd.DataFrame(rows, columns=ALERT_COLUMNS)
    if not alerts.empty:
        alerts = alerts.sort_values(["date", "alert_type"]).reset_index(drop=True)
    return alerts, history


def _dominant_shift_rows(df, weekly, work, history, support, week_groups,
                         week_label_counts, label_corpus, breadth, documents,
                         id_to_topic, topic_names):
    """主导情绪发生持续切换时补一条规则型预警，并用该情绪的文本做归因。"""
    rows = []
    dominant = work["dominant_label"].to_list()
    weeks = list(work.index)
    labels_array = df["pred_label"].to_numpy()
    for i in range(1, len(weeks)):
        week, previous = weeks[i], dominant[i - 1]
        current = dominant[i]
        if current == previous or week not in week_groups:
            continue
        # 新主导情绪需连续保持若干周，单周反超不计为切换。
        following = dominant[i + 1: i + DOMINANT_PERSIST_WEEKS]
        if following and any(value != current for value in following):
            continue
        if pd.isna(support.loc[week]) or weekly.at[week, "n_posts"] < support.loc[week]:
            continue
        positions = week_groups[week]
        positions_current = positions[labels_array[positions] == current]
        if len(positions_current) == 0:
            continue
        n_posts = int(weekly.at[week, "n_posts"])
        current_share = float(work.at[week, current])
        previous_share = float(work.at[week, previous])
        # 新主导必须明显高出原主导，否则中性/快乐份额接近时的反复反超会造成假切换。
        if not np.isfinite(current_share) or not np.isfinite(previous_share):
            continue
        if current_share - previous_share < DOMINANT_SHIFT_MARGIN:
            continue
        value = current_share
        threshold = float(work.at[weeks[i - 1], current])
        q_value = history.at[week, f"q_{current}_ratio"]
        z_score = history.at[week, f"z_{current}_ratio"]
        wilson_low, wilson_high = _wilson_interval(value * n_posts, n_posts)
        drivers = ""
        driver_scores = ""
        if documents is not None:
            counter = week_label_counts.get((week, current), Counter())
            base_counts = label_corpus[current].copy()
            base_counts.subtract(counter)
            if counter:
                found = log_odds_drivers(counter, base_counts)
                drivers, driver_scores = format_drivers(found)
        rows.append({
            "date": week.strftime("%Y-%m-%d"),
            "alert_type": "emotion_shift",
            "indicator": "dominant_label",
            "value": value,
            "threshold": threshold,
            "z_score": float(z_score) if np.isfinite(z_score) else np.nan,
            "ewma_z": np.nan,
            "cusum": np.nan,
            "p_value": np.nan,
            "q_value": float(q_value) if np.isfinite(q_value) else np.nan,
            # 规则型事件：结构性切换本身即需要关注，故至少为中。
            "severity": "high" if np.isfinite(q_value) and q_value <= BH_ALPHA else "medium",
            "source": "rule",
            "wilson_low": wilson_low,
            "wilson_high": wilson_high,
            "n_posts": n_posts,
            "dominant": current,
            "breadth": int(breadth.loc[week]),
            "related_topic": describe_subset(
                positions_current, df, documents, id_to_topic, topic_names
            ) if documents is not None else "高频词：无",
            "drivers": drivers,
            "driver_z": driver_scores,
            "sample_id": representative_samples(df, positions_current, False),
        })
    return rows


def build_alerts(df, weekly, documents):
    alerts, history = detect_alerts(df, weekly, documents)
    alerts.to_csv(
        TIMELINE_DIR / "alerts.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    control = history.reset_index()
    control["week_start"] = control["week_start"].dt.strftime("%Y-%m-%d")
    control.to_csv(
        TIMELINE_DIR / "alert_control.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return alerts, history
