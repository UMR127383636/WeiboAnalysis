# -*- coding: utf-8 -*-
"""系统数据与计算层：读取预测结果、筛选聚合、动态预警、共现网络和 BERT 推理封装。

界面层见 app.py；本模块不写任何文件，所有结果都在内存中返回。
"""
from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = BASE_DIR.parent
BERT_DIR = PACKAGE_DIR / "model_train" / "bert"
RESULT_ROOT = PACKAGE_DIR / "bert_rdrop10_s42_results"
PRED_CSV = RESULT_ROOT / "model_train/out/weibocov_pred.csv"
MEMBER_RESULTS = RESULT_ROOT / "model_train/out/member_results"
TIMELINE_DIR = RESULT_ROOT / "opinion_monitor/timeline"
TOPIC_DIR = RESULT_ROOT / "opinion_monitor/topic"
FIGURE_DIR = RESULT_ROOT / "opinion_monitor/figures"
WEIGHTS_SHA = "ef77a104b84e606ca60e207b038b35abcd96735282847cb71577e5859bf8661c"

def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

@st.cache_data(show_spinner=False)
def result_ready():
    try:
        m = json.loads((RESULT_ROOT / "manifest.json").read_text(encoding="utf-8"))
        u = m.get("timeline_upgrade", {})
        names = ("weekly_stats.csv", "alerts.csv", "stages.csv", "stage_selection.csv", "stage_stability.csv", "stage_network_summary.csv")
        return (m.get("completed") is True and m.get("model") == "bert_rdrop10_s42"
                and m.get("weights_sha256") == WEIGHTS_SHA
                and m.get("test_records") == 8000 and m.get("weibo_records") == 12000
                and u.get("completed") is True and u.get("source_prediction_sha256") == m.get("weibo_prediction_sha256")
                and file_sha(PRED_CSV) == m.get("weibo_prediction_sha256")
                and file_sha(MEMBER_RESULTS / "pred_bert_rdrop10_s42_test.csv") == m.get("test_prediction_sha256")
                and (MEMBER_RESULTS / "eval_bert.json").is_file()
                and all(n in u.get("outputs", {}) for n in names)
                and all(n in u.get("topic_outputs", {}) for n in ("analysis_tokens.csv", "doc_topic_dist.csv", "topic_emotion_table.csv"))
                and bool(u.get("figures")) and bool(u.get("dictionaries")) and bool(u.get("source_code"))
                and all(file_sha(TIMELINE_DIR / n) == v for n, v in u["outputs"].items())
                and all(file_sha(TOPIC_DIR / n) == v for n, v in u["topic_outputs"].items())
                and all(file_sha(FIGURE_DIR / n) == v for n, v in u["figures"].items())
                and all(file_sha(PACKAGE_DIR / "data/dict" / n) == v for n, v in u["dictionaries"].items())
                and all(file_sha(PACKAGE_DIR / n) == v for n, v in u["source_code"].items()))
    except (OSError, ValueError, TypeError, KeyError):
        return False

BERT_RESULTS_READY = result_ready()
sys.path.insert(0, str(BASE_DIR / "timeline"))
from alert_analysis import detect_alerts  # noqa: E402
from cooc_analysis import describe_graph  # noqa: E402
from data_processing import clean_tokens  # noqa: E402
from settings import COLORS, GRAPH_COLORS, LABELS, NEGATIVE_LABELS  # noqa: E402

EMOTION_CN = {
    "angry": "愤怒",
    "fear": "恐惧",
    "happy": "快乐",
    "neutral": "中性",
    "sad": "悲伤",
    "surprise": "惊奇",
}
EMOTION_COLORS = dict(zip(LABELS, COLORS))


@st.cache_resource(show_spinner=False)
def load_base() -> pd.DataFrame:
    """读取唯一预测结果，只做类型整理，不修改源文件。"""
    columns = [
        "_id", "created_at", "content", "content_raw", "tokens_filtered",
        "pred_label", "score", "like_num", "repost_num", "comment_num",
    ]
    df = pd.read_csv(
        PRED_CSV, encoding="utf-8-sig", dtype={"_id": str}, usecols=columns
    )
    analysis = pd.read_csv(TOPIC_DIR / "analysis_tokens.csv", dtype={"_id": str}, keep_default_na=False, encoding="utf-8-sig")
    if not analysis["_id"].is_unique or set(analysis["_id"]) != set(df["_id"]):
        raise ValueError("Analysis tokens do not match BERT prediction IDs")
    df = df.drop(columns=["tokens_filtered"]).merge(analysis, on="_id", validate="one_to_one").rename(columns={"tokens_analysis": "tokens_filtered"})
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["created_at", "pred_label"]).copy()
    df["week_start"] = df["created_at"].dt.to_period("W-SAT").dt.start_time
    df["content"] = df["content"].fillna("").astype(str)
    df["content_raw"] = df.get("content_raw", df["content"]).fillna("").astype(str)
    for column in ("like_num", "repost_num", "comment_num"):
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
    df["engagement"] = df[["like_num", "repost_num", "comment_num"]].sum(axis=1)
    df["confidence"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)


def filter_base(df, start, end, labels, keyword):
    """按日期区间、情绪类别和关键词筛选；关键词为空时不生效。"""
    mask = (df["created_at"] >= pd.Timestamp(start)) & (
        df["created_at"] < pd.Timestamp(end) + pd.Timedelta(days=1)
    )
    if labels:
        mask &= df["pred_label"].isin(labels)
    keyword = (keyword or "").strip()
    if keyword:
        mask &= df["content"].str.contains(keyword, case=False, regex=False)
    return df.loc[mask].reset_index(drop=True)


def period_stats(df, freq="W"):
    """按周或月聚合；索引为周期开始日期，缺失周期补 0。"""
    if df.empty:
        return pd.DataFrame(columns=["n_posts"] + LABELS + ["negative_ratio"])
    if freq == "W":
        key = df["created_at"].dt.to_period("W-SAT").dt.start_time
        step, rule = 7, "7D"
    else:
        key = df["created_at"].dt.to_period("M").dt.start_time
        step, rule = None, "MS"
    work = df.assign(_period=key)
    full = pd.date_range(work["_period"].min(), work["_period"].max(), freq=rule, name="_period")
    n_posts = work.groupby("_period").size().reindex(full, fill_value=0)
    counts = pd.crosstab(work["_period"], work["pred_label"]).reindex(
        index=full, columns=LABELS, fill_value=0
    )
    stats = counts.div(n_posts.replace(0, np.nan), axis=0).fillna(0.0)
    stats.insert(0, "n_posts", n_posts.astype(int))
    stats["negative_ratio"] = stats[NEGATIVE_LABELS].sum(axis=1)
    return stats[["n_posts"] + LABELS + ["negative_ratio"]]


def emotion_totals(df):
    counts = df["pred_label"].value_counts().reindex(LABELS, fill_value=0)
    total = int(counts.sum()) or 1
    return pd.DataFrame({
        "label": LABELS,
        "emotion": [EMOTION_CN[label] for label in LABELS],
        "count": counts.to_numpy(dtype=int),
        "ratio": counts.to_numpy(dtype=float) / total,
    })


@st.cache_resource(show_spinner="正在清洗文本…")
def documents_for(start, end, labels, keyword):
    """按筛选条件清洗一次并复用；分词结果体积较大，用资源缓存避免反复复制。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    return clean_tokens(df.reset_index(drop=True))


@st.cache_data(show_spinner=False)
def top_words_for(start, end, labels, keyword, n=20):
    documents = documents_for(start, end, labels, keyword)
    if not documents:
        return pd.DataFrame(columns=["word", "count"])
    counts = pd.Series([w for doc in documents for w in doc]).value_counts().head(n)
    return counts.rename_axis("word").reset_index(name="count")


@st.cache_data(show_spinner=False)
def filtered_csv(start, end, labels, keyword):
    """下载用 CSV 只保留分析必需列，避免把分词中间列全部导出。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    columns = [
        "_id", "created_at", "content", "pred_label", "confidence",
        "like_num", "repost_num", "comment_num",
    ]
    out = df[columns].copy()
    out["created_at"] = out["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False)
def stats_for(start, end, labels, keyword, freq):
    return period_stats(filter_base(load_base(), start, end, labels, keyword), freq)


@st.cache_data(show_spinner=False)
def all_stats_for(freq):
    return period_stats(load_base(), freq)


@st.cache_data(show_spinner=False)
def alerts_for(start, end, labels, keyword, window, min_history, quantile):
    df = filter_base(load_base(), start, end, labels, keyword)
    documents = documents_for(start, end, labels, keyword)
    return compute_alerts(df, window, min_history, quantile, documents)


def compute_alerts(df, window=8, min_history=4, quantile=0.90, documents=None):
    """与脚本共用的预警检测：滚动分位 + STL 去季节 + EWMA/CUSUM + BH 校正。"""
    columns = [
        "date", "alert_type", "indicator", "value", "threshold", "z_score",
        "ewma_z", "cusum", "p_value", "q_value", "severity", "source",
        "wilson_low", "wilson_high", "n_posts", "dominant", "breadth",
        "related_topic", "drivers", "driver_z", "sample_id",
    ]
    weekly = period_stats(df, "W")
    if len(weekly) <= min_history or df.empty:
        return pd.DataFrame(columns=columns)
    alerts, _ = detect_alerts(df, weekly, documents, window, min_history, quantile)
    return alerts


@st.cache_data(show_spinner="正在计算共现网络…")
def cooccurrence_for(start, end, labels, keyword, top_n=50, window=5, min_weight=5, quantile=0.90):
    """在当前筛选条件下重建网络，使图表随筛选联动；返回节点、边和边权阈值。"""
    df = filter_base(load_base(), start, end, labels, keyword)
    if df.empty:
        return pd.DataFrame(columns=["word", "freq", "degree"]), pd.DataFrame(
            columns=["source", "target", "weight"]
        ), 0
    documents = documents_for(start, end, labels, keyword)
    frequencies = pd.Series([w for doc in documents for w in doc]).value_counts()
    top_words = frequencies.head(top_n).index.tolist()
    top_set = set(top_words)
    pair_counts = {}
    for document in documents:
        filtered = [w for w in document if w in top_set]
        pairs = set()
        for i in range(max(0, len(filtered) - window + 1)):
            chunk = filtered[i:i + window]
            for a in range(len(chunk)):
                for b in range(a + 1, len(chunk)):
                    if chunk[a] != chunk[b]:
                        pairs.add(tuple(sorted((chunk[a], chunk[b]))))
        for pair in pairs:
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
    threshold = max(min_weight, int(np.ceil(np.quantile(list(pair_counts.values()), quantile)))) \
        if pair_counts else min_weight
    graph = nx.Graph()
    graph.add_nodes_from(top_words)
    graph.add_edges_from(
        (source, target, {"weight": weight})
        for (source, target), weight in pair_counts.items()
        if weight >= threshold
    )
    nodes, _, _, _ = describe_graph(graph, frequencies.to_dict())
    edges = pd.DataFrame([
        {"source": s, "target": t, "weight": int(w)}
        for (s, t), w in pair_counts.items() if w >= threshold
    ], columns=["source", "target", "weight"]).sort_values(["weight", "source", "target"], ascending=[False, True, True]).reset_index(drop=True)
    return nodes, edges, int(threshold)


@st.cache_data(show_spinner=False)
def load_stages():
    path = TIMELINE_DIR / "stages.csv"
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_stage_quality():
    """阶段数比较、bootstrap 稳定性与四阶段敏感性划分。"""
    def read(name):
        path = TIMELINE_DIR / name
        return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()

    return {
        "selection": read("stage_selection.csv"),
        "stability": read("stage_stability.csv"),
        "alternative": read("stages_k4_sensitivity.csv"),
    }


@st.cache_data(show_spinner=False)
def load_stage_network_summary():
    path = TIMELINE_DIR / "stage_network_summary.csv"
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metrics():
    path = MEMBER_RESULTS / "eval_bert.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("test_metrics", {}).get("overall", {})


@st.cache_resource(show_spinner="正在加载 BERT 模型…")
def get_predictor():
    sys.path.insert(0, str(BERT_DIR))
    from bert_infer import EmotionPredictor

    weights = BERT_DIR / "save_model/bert_rdrop10_s42/model.safetensors"
    if file_sha(weights) != WEIGHTS_SHA:
        raise ValueError("BERT weights mismatch; run git lfs pull.")
    return EmotionPredictor()


@st.cache_data(show_spinner="模型推理中…")
def predict_texts(texts):
    """返回六类概率，按输入顺序；空文本由界面层提前过滤。"""
    predictor = get_predictor()
    rows = predictor.predict_batch(list(texts), batch_size=8)
    return [
        {
            "text": row["text"],
            "label": row["pred_label"],
            "score": float(row["score"]),
            "probs": {label: float(row[f"p_{label}"]) for label in LABELS},
        }
        for row in rows
    ]


@st.cache_resource(show_spinner=False)
def load_topics():
    """读取成员4的话题结果；文件缺失时返回空表，由界面降级提示。"""
    def read(name, **kwargs):
        path = TOPIC_DIR / f"{name}.csv"
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs) if path.exists() else pd.DataFrame()

    return {
        "names": read("topic_name"),
        "dist": read("doc_topic_dist", dtype={"_id": str}),
        "emotion": read("topic_emotion_table"),
        "keywords": read("topic_keywords"),
        "month": read("topic_month_share"),
        "coherence": read("topic_coherence"),
        "examples": read("topic_examples", dtype={"_id": str}),
        "sensitivity": read("duplicate_sensitivity"),
    }
