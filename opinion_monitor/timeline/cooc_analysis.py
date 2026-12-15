# -*- coding: utf-8 -*-
"""高频词共现网络：节点/边统计、卢万社区划分、中心性与分阶段演化对比。"""
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from settings import (
    COOC_WINDOW,
    EDGE_QUANTILE,
    MIN_EDGE_WEIGHT,
    NETWORK_TOP_N,
    RANDOM_SEED,
    STAGE_NETWORK_TOP_N,
    TIMELINE_DIR,
)


def _count_pairs(documents, top_set, window):
    pair_counts = Counter()
    for document in documents:
        # 先选高频词，再使用固定窗口；同一微博内相同词对只计一次。
        filtered = [word for word in document if word in top_set]
        document_pairs = set()
        for start in range(max(0, len(filtered) - window + 1)):
            chunk = filtered[start:start + window]
            for source, target in combinations(chunk, 2):
                if source != target:
                    document_pairs.add(tuple(sorted((source, target))))
        pair_counts.update(document_pairs)
    return pair_counts


def build_graph_from_documents(documents, top_n=NETWORK_TOP_N, window=COOC_WINDOW,
                               min_weight=MIN_EDGE_WEIGHT, edge_quantile=EDGE_QUANTILE):
    """由文档词序列构建高频词共现网络，阈值取边权分布的分位数。"""
    frequencies = Counter(word for document in documents for word in document)
    top_words = [word for word, _ in frequencies.most_common(top_n)]
    pair_counts = _count_pairs(documents, set(top_words), window)
    edge_threshold = max(
        min_weight,
        int(np.ceil(np.quantile(list(pair_counts.values()), edge_quantile))),
    ) if pair_counts else min_weight
    edges = sorted(
        (source, target, weight)
        for (source, target), weight in pair_counts.items()
        if weight >= edge_threshold
    )
    graph = nx.Graph()
    graph.add_nodes_from(top_words)
    graph.add_edges_from(
        (source, target, {"weight": weight}) for source, target, weight in edges
    )
    return graph, frequencies, edge_threshold, top_words


def describe_graph(graph, frequencies):
    """计算卢万社区与三类中心性，返回节点表、社区映射和模块度。"""
    communities = sorted(
        nx.community.louvain_communities(graph, weight="weight", seed=RANDOM_SEED),
        key=len, reverse=True,
    )
    community_of = {
        node: index + 1
        for index, community in enumerate(communities)
        for node in community
    }
    modularity = (
        float(nx.community.modularity(graph, communities, weight="weight"))
        if graph.number_of_edges() else 0.0
    )
    degree = dict(graph.degree())
    weighted_degree = dict(graph.degree(weight="weight"))
    betweenness = nx.betweenness_centrality(graph, weight=None, normalized=True)
    pagerank = nx.pagerank(graph, weight="weight")
    nodes = pd.DataFrame([
        {
            "word": word,
            "freq": int(frequencies[word]),
            "degree": int(degree[word]),
            "weighted_degree": int(weighted_degree[word]),
            "betweenness": float(betweenness[word]),
            "pagerank": float(pagerank[word]),
            "community": int(community_of[word]),
        }
        for word in graph.nodes
    ])
    return nodes, community_of, communities, modularity


def community_table(nodes):
    """社区摘要：规模、词频合计与按 PageRank 排序的代表词。"""
    rows = []
    for community, part in nodes.groupby("community"):
        part = part.sort_values("pagerank", ascending=False)
        rows.append({
            "community": int(community),
            "size": int(len(part)),
            "total_freq": int(part["freq"].sum()),
            "top_words": "、".join(part["word"].head(6)),
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def build_cooccurrence(documents):
    graph, frequencies, edge_threshold, _ = build_graph_from_documents(documents)
    nodes, community_of, communities, modularity = describe_graph(graph, frequencies)
    nodes.to_csv(
        TIMELINE_DIR / "cooc_nodes.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    edges = pd.DataFrame(
        [
            {"source": source, "target": target, "weight": int(data["weight"])}
            for source, target, data in graph.edges(data=True)
        ],
        columns=["source", "target", "weight"],
    )
    if not edges.empty:
        edges = edges.sort_values(
            ["weight", "source", "target"], ascending=[False, True, True]
        ).reset_index(drop=True)
    edges.to_csv(
        TIMELINE_DIR / "cooc_edges.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    community_table(nodes).to_csv(
        TIMELINE_DIR / "cooc_communities.csv", index=False,
        encoding="utf-8", lineterminator="\n"
    )
    return graph, frequencies, edge_threshold, nodes, community_of, modularity


def build_stage_networks(df, documents, stages):
    """按阶段分别建网，输出可比指标与节点表，用于观察用词结构的演化。"""
    summary_rows = []
    node_frames = []
    stage_graphs = []
    previous_words = None
    for _, stage in stages.iterrows():
        start = pd.Timestamp(stage["start_date"])
        end = pd.Timestamp(stage["end_date"]) + pd.Timedelta(days=1)
        positions = df.index[(df["created_at"] >= start) & (df["created_at"] < end)].to_numpy()
        stage_documents = [documents[position] for position in positions]
        graph, frequencies, threshold, top_words = build_graph_from_documents(
            stage_documents, STAGE_NETWORK_TOP_N
        )
        nodes, community_of, communities, modularity = describe_graph(graph, frequencies)
        nodes.insert(0, "stage_index", int(stage["stage_index"]))
        nodes.insert(1, "stage_name", stage["stage_name"])
        node_frames.append(nodes)
        words = set(top_words)
        overlap = (
            len(words & previous_words) / len(words | previous_words)
            if previous_words else np.nan
        )
        previous_words = words
        summary_rows.append({
            "stage_index": int(stage["stage_index"]),
            "stage_name": stage["stage_name"],
            "n_posts": int(len(stage_documents)),
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "communities": int(len(communities)),
            "modularity": modularity,
            "density": float(nx.density(graph)),
            "edge_threshold": int(threshold),
            "jaccard_prev": float(overlap) if np.isfinite(overlap) else np.nan,
            "top_pagerank": "、".join(
                nodes.sort_values("pagerank", ascending=False)["word"].head(5)
            ),
        })
        stage_graphs.append({
            "stage_name": stage["stage_name"],
            "graph": graph,
            "frequencies": frequencies,
            "community_of": community_of,
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        TIMELINE_DIR / "stage_network_summary.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    pd.concat(node_frames, ignore_index=True).to_csv(
        TIMELINE_DIR / "stage_cooc_nodes.csv", index=False,
        encoding="utf-8", float_format="%.6f", lineterminator="\n"
    )
    return summary, stage_graphs
