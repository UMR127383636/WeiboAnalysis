# -*- coding: utf-8 -*-
"""输入校验、文本派生清洗、周级统计和话题辅助函数。"""
from collections import Counter
import re

import numpy as np
import pandas as pd

from settings import (
    EXTRA_STOPWORDS,
    INPUT_CSV,
    LABELS,
    NEGATIVE_LABELS,
    STOPWORDS_CSV,
    TIMELINE_DIR,
    TOPIC_DIR,
)

NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?$")
WORD_RE = re.compile(r"[A-Za-z\u4e00-\u9fff]")


def load_input():
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", dtype={"_id": str})
    required = {"_id", "created_at", "tokens_filtered", "pred_label", "score",
                "like_num", "repost_num", "comment_num"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"输入缺少字段：{sorted(missing)}")
    if df["_id"].isna().any() or df["_id"].duplicated().any():
        raise ValueError("_id 存在缺失或重复，无法生成可追溯的预警样本")
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    if df["created_at"].isna().any():
        raise ValueError("created_at 存在无法解析的时间")
    unknown = set(df["pred_label"].dropna()).difference(LABELS)
    if unknown:
        raise ValueError(f"存在未知情绪标签：{sorted(unknown)}")
    # 互动量为三项计数之和，仅在内存中派生。
    df["engagement"] = df[["like_num", "repost_num", "comment_num"]].sum(axis=1)
    return df.sort_values("created_at").reset_index(drop=True)


def clean_tokens(df):
    """在内存中派生清洗词序列，原 CSV 保持不变。"""
    stopwords = {
        line.strip().lower()
        for line in STOPWORDS_CSV.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    }
    documents = []
    for text in df["tokens_filtered"].fillna(""):
        words = []
        for raw in str(text).split():
            token = raw.strip().lower()
            if not token or token in EXTRA_STOPWORDS:
                continue
            if token in stopwords:
                continue
            if NUMBER_RE.fullmatch(token) or not WORD_RE.search(token):
                continue
            words.append(token)
        documents.append(words)
    return documents


def build_weekly_stats(df):
    # W-SAT 表示周日至周六；week_start 使用该周周日，完整覆盖首尾自然周。
    df["week_start"] = df["created_at"].dt.to_period("W-SAT").dt.start_time
    week_index = pd.date_range(
        df["week_start"].min(), df["week_start"].max(), freq="7D", name="week_start"
    )
    n_posts = df.groupby("week_start").size().reindex(week_index, fill_value=0)
    counts = pd.crosstab(df["week_start"], df["pred_label"]).reindex(
        index=week_index, columns=LABELS, fill_value=0
    )
    weekly = counts.div(n_posts.replace(0, np.nan), axis=0).fillna(0.0)
    weekly.insert(0, "n_posts", n_posts.astype(int))
    weekly["negative_ratio"] = weekly[NEGATIVE_LABELS].sum(axis=1)
    weekly = weekly[["n_posts"] + LABELS + ["negative_ratio"]]

    output = weekly.reset_index()
    output["week_start"] = output["week_start"].dt.strftime("%Y-%m-%d")
    output.to_csv(
        TIMELINE_DIR / "weekly_stats.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return weekly


def load_topic_mapping():
    """成员4结果存在则接入，否则由调用方使用明确标注的高频词。"""
    doc_path = TOPIC_DIR / "doc_topic_dist.csv"
    name_path = TOPIC_DIR / "topic_name.csv"
    if not doc_path.exists():
        return {}, {}
    doc = pd.read_csv(doc_path, encoding="utf-8-sig", dtype={"_id": str, "topic_id": str})
    if not {"_id", "topic_id"}.issubset(doc.columns):
        return {}, {}
    id_to_topic = dict(zip(doc["_id"].astype(str), doc["topic_id"].astype(str)))
    topic_names = {}
    if name_path.exists():
        names = pd.read_csv(name_path, encoding="utf-8-sig", dtype={"topic_id": str})
        if {"topic_id", "topic_name"}.issubset(names.columns):
            topic_names = dict(zip(names["topic_id"].astype(str), names["topic_name"].astype(str)))
    return id_to_topic, topic_names


def describe_subset(indices, df, documents, id_to_topic, topic_names):
    if id_to_topic:
        topics = [id_to_topic.get(str(df.at[i, "_id"])) for i in indices]
        topics = [topic for topic in topics if topic and topic != "nan"]
        if topics:
            topic_id = Counter(topics).most_common(1)[0][0]
            name = topic_names.get(topic_id)
            return f"{topic_id}:{name}" if name else f"topic_{topic_id}"
    frequencies = Counter(word for i in indices for word in documents[i])
    keywords = [word for word, _ in frequencies.most_common(3)]
    return "高频词：" + "、".join(keywords) if keywords else "高频词：无"


def representative_samples(df, indices, negative_only=False):
    subset = df.loc[indices].copy()
    if negative_only:
        subset = subset[subset["pred_label"].isin(NEGATIVE_LABELS)]
    if subset.empty:
        subset = df.loc[indices].copy()
    for column in ["like_num", "repost_num", "comment_num", "score"]:
        subset[column] = pd.to_numeric(subset[column], errors="coerce").fillna(0)
    subset["_engagement"] = subset[["like_num", "repost_num", "comment_num"]].sum(axis=1)
    subset = subset.sort_values(["_engagement", "score"], ascending=False)
    return ";".join(subset["_id"].astype(str).head(3))
