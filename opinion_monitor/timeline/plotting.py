# -*- coding: utf-8 -*-
"""成员5全部图表的统一样式与绘制函数。"""
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from settings import (
    COLORS,
    COOC_WINDOW,
    CUSUM_LIMIT,
    EWMA_LAMBDA,
    EWMA_LIMIT,
    FIGURE_DIR,
    GRAPH_COLORS,
    LABELS,
    RANDOM_SEED,
    SEQ_COLORS,
)


def configure_plotting():
    """统一中文字体、字号、配色和图幅；返回实际可用的中文字体。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    chinese_font = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chinese_font, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.edgecolor": "#DCDDE1",
        "grid.color": "#DCDDE1",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.55,
    })
    return chinese_font


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig, filename):
    fig.savefig(FIGURE_DIR / filename, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def format_month_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xlabel("时间")


def plot_weekly_volume(weekly, alerts, history):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        weekly.index, weekly["n_posts"], color=SEQ_COLORS[-1], linewidth=2,
        marker="o", markersize=3.5, label="周发文量", zorder=3
    )
    threshold = history["n_posts"]
    ax.plot(
        weekly.index, threshold, color=COLORS[1], linewidth=1.5,
        linestyle="--", label="前8周历史90%分位数", zorder=2
    )
    volume_alerts = alerts[alerts["alert_type"] == "weekly_volume"] if not alerts.empty else alerts
    if not volume_alerts.empty:
        dates = pd.to_datetime(volume_alerts["date"])
        values = [weekly.at[date, "n_posts"] for date in dates]
        ax.scatter(
            dates, values, s=65, color=COLORS[0], edgecolor=SEQ_COLORS[-1],
            linewidth=1.2, label="发文量预警", zorder=4
        )
    ax.set_title("微博周级发文量与动态预警")
    ax.set_ylabel("抽样微博数（条）")
    format_month_axis(ax)
    style_axes(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.text(
        0.01, 0.01, "注：发文量为12000条抽样微博中的周频，不代表全网真实发文规模。",
        fontsize=9, color="#666666"
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, "fig_weekly_volume.png")


def plot_weekly_emotion(weekly):
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.stackplot(
        weekly.index, [weekly[label].to_numpy() for label in LABELS],
        labels=LABELS, colors=COLORS, alpha=0.95
    )
    ax.set_title("六类情绪周级占比演化")
    ax.set_ylabel("情绪占比")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    format_month_axis(ax)
    style_axes(ax)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12),
        ncol=6, frameon=False, columnspacing=1.4
    )
    fig.tight_layout()
    save_figure(fig, "fig_weekly_emotion.png")


def plot_stages(weekly, stages):
    fig, ax = plt.subplots(figsize=(14, 7))
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    for i, stage in stages.iterrows():
        start = pd.Timestamp(stage["start_date"])
        end = pd.Timestamp(stage["end_date"]) + pd.Timedelta(days=1)
        ax.axvspan(start, end, color=SEQ_COLORS[i % len(SEQ_COLORS)], alpha=0.20, zorder=0)
        midpoint = start + (end - start) / 2
        ax.text(
            midpoint, 0.97, f"阶段{i + 1}", transform=transform,
            ha="center", va="top", fontsize=9, fontweight="bold"
        )
        if i > 0:
            ax.axvline(start, color="#999999", linestyle="--", linewidth=1.0, zorder=1)
    ax.plot(
        weekly.index, weekly["n_posts"], color=SEQ_COLORS[-1], linewidth=1.8,
        label="周发文量", zorder=3
    )
    ax.set_ylabel("抽样微博数（条）")
    ax.set_title("事件阶段划分与舆情时序变化")
    format_month_axis(ax)
    style_axes(ax)

    ax2 = ax.twinx()
    ax2.plot(
        weekly.index, weekly["negative_ratio"], color=COLORS[4], linewidth=2.0,
        label="负向情绪占比", zorder=4
    )
    ax2.set_ylabel("负向情绪占比")
    ax2.set_ylim(bottom=0)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.spines["top"].set_visible(False)
    lines = [
        line for line in ax.get_lines() + ax2.get_lines()
        if not line.get_label().startswith("_")
    ]
    ax.legend(
        lines, [line.get_label() for line in lines], frameon=False,
        loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2
    )
    caption = "；".join(
        f"阶段{i + 1}：{stage['stage_name']}" for i, stage in stages.iterrows()
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save_figure(fig, "fig_stages.png")


def plot_cooccurrence(graph, frequencies, chinese_font, edge_threshold,
                      community_of=None, modularity=0.0):
    fig, ax = plt.subplots(figsize=(14, 12))
    active_nodes = [word for word in graph if graph.degree(word) > 0]
    isolated_nodes = [word for word in graph if graph.degree(word) == 0]
    positions = nx.spring_layout(
        graph.subgraph(active_nodes), seed=RANDOM_SEED,
        k=3.0 / np.sqrt(max(len(active_nodes), 1)), iterations=500, weight=None
    )
    # 孤立词不参与弹簧力学计算，均匀放在底部，避免其坐标把主网络压缩到中心。
    for i, word in enumerate(isolated_nodes):
        x = np.linspace(-0.9, 0.9, len(isolated_nodes))[i]
        positions[word] = np.array([x, -1.25])
    node_freq = np.array([frequencies[word] for word in graph.nodes], dtype=float)
    max_freq = node_freq.max() if len(node_freq) else 1.0
    node_sizes = 300 + 2200 * np.sqrt(node_freq / max_freq)
    weights = [data["weight"] for _, _, data in graph.edges(data=True)] or [1]
    max_weight = max(weights)
    nx.draw_networkx_edges(
        graph, positions, ax=ax, edge_color=COLORS[1], alpha=0.38,
        width=[
            0.4 + 2.2 * np.log1p(data["weight"]) / np.log1p(max_weight)
            for _, _, data in graph.edges(data=True)
        ]
    )
    communities = (
        sorted({community_of[word] for word in graph.nodes}) if community_of else [0]
    )
    color_map = {
        community: GRAPH_COLORS[(community - 1) % len(GRAPH_COLORS)]
        for community in communities
    }
    node_colors = (
        [color_map[community_of[word]] for word in graph.nodes]
        if community_of else SEQ_COLORS[2]
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=ax, node_size=node_sizes, node_color=node_colors,
        alpha=0.92, linewidths=0.7, edgecolors="white"
    )
    nx.draw_networkx_labels(
        graph, positions, ax=ax, font_family=chinese_font, font_size=9,
        font_color="#333333"
    )
    # 颜色改为编码卢万社区，词频由节点面积表达，故用图例替代色条。
    handles = [
        plt.Line2D(
            [], [], marker="o", linestyle="", markersize=8,
            markerfacecolor=color_map[community], markeredgecolor="white",
            label=f"社区{community}",
        )
        for community in communities
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9, ncol=2)
    ax.set_title(
        f"高频词共现网络（Top{len(graph)}词，{len(communities)}个社区，"
        f"模块度={modularity:.3f}，窗口={COOC_WINDOW}，边权≥{edge_threshold}）",
        pad=18
    )
    ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "fig_cooc_network.png")


EMOTION_CN = {
    "angry": "愤怒", "fear": "恐惧", "happy": "快乐",
    "neutral": "中性", "sad": "悲伤", "surprise": "惊奇",
}


def plot_alert_control(weekly, history, alerts):
    """上图：六类情绪稳健 z 热力图（横跨整行）；下图：发文量与负向占比的 EWMA/CUSUM 诊断。"""
    fig = plt.figure(figsize=(14, 11))
    layout = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], hspace=0.38, wspace=0.18)
    heat = fig.add_subplot(layout[0, :])
    panels = [
        ("n_posts", "周发文量", fig.add_subplot(layout[1, 0]), fig.add_subplot(layout[1, 1])),
        ("negative_ratio", "负向情绪占比", fig.add_subplot(layout[2, 0]), fig.add_subplot(layout[2, 1])),
    ]

    # 六类情绪 × 周的稳健 z：正向越高代表该类情绪突然变多，负向代表突然变少。
    z_matrix = np.vstack([
        history[f"z_{label}_ratio"].to_numpy(dtype=float) for label in LABELS
    ])
    x_positions = np.arange(len(weekly) + 1)
    mesh = heat.pcolormesh(
        x_positions, np.arange(len(LABELS) + 1), z_matrix,
        cmap="RdBu_r", vmin=-3, vmax=3, shading="flat",
    )
    heat.set_yticks(np.arange(len(LABELS)) + 0.5)
    heat.set_yticklabels([EMOTION_CN[label] for label in LABELS])
    heat.invert_yaxis()
    month_ticks = [0] + [
        position for position in range(1, len(weekly))
        if weekly.index[position].month != weekly.index[position - 1].month
    ]
    heat.set_xticks(month_ticks)
    heat.set_xticklabels(
        [weekly.index[position].strftime("%Y-%m") for position in month_ticks],
        rotation=45, ha="right",
    )
    heat.set_title("六类情绪稳健 z（红=骤增，蓝=骤减）", fontsize=13)
    heat.grid(False)
    fig.colorbar(mesh, ax=heat, pad=0.01, fraction=0.04, label="稳健 z")

    # 主导情绪切换周用竖虚线标出，便于把结构性事件和逐类情绪的涨落对照起来。
    shift_dates = []
    if not alerts.empty:
        shift_dates = pd.to_datetime(
            alerts.loc[alerts["alert_type"] == "emotion_shift", "date"]
        ).tolist()
    week_positions = {stamp: position for position, stamp in enumerate(weekly.index)}
    for stamp in shift_dates:
        if stamp in week_positions:
            heat.axvline(week_positions[stamp], color="#B5651D", linestyle=":", linewidth=1.0)
        for _, _, left_ax, right_ax in panels:
            for ax in (left_ax, right_ax):
                ax.axvline(stamp, color="#B5651D", linestyle=":", linewidth=1.0, alpha=0.8)

    ewma_limit = EWMA_LIMIT * np.sqrt(EWMA_LAMBDA / (2 - EWMA_LAMBDA))
    for indicator, name, left, right in panels:
        z_scores = history[f"z_{indicator}"]
        ewma = history[f"ewma_{indicator}"]
        cusum = history[f"cusum_{indicator}"]
        left.plot(weekly.index, z_scores, color="#C9C4C0", linewidth=1.0, label="稳健标准化偏差")
        left.plot(weekly.index, ewma, color=SEQ_COLORS[-1], linewidth=2.0, label="EWMA")
        left.axhline(ewma_limit, color=COLORS[0], linestyle="--", linewidth=1.2, label="控制上限")
        left.axhline(0, color="#999999", linewidth=0.8)
        marked = alerts[alerts["indicator"] == indicator] if not alerts.empty else alerts
        if not marked.empty:
            dates = pd.to_datetime(marked["date"])
            left.scatter(dates, marked["ewma_z"], s=55, color=COLORS[0],
                         edgecolor=SEQ_COLORS[-1], linewidth=1.0, zorder=4, label="预警周")
        left.set_title(f"{name} · EWMA 控制图", fontsize=13)
        left.set_ylabel("标准化偏差")
        style_axes(left)
        left.legend(frameon=False, fontsize=9, loc="upper left")

        right.plot(weekly.index, cusum, color=SEQ_COLORS[-1], linewidth=2.0, label="CUSUM")
        right.axhline(CUSUM_LIMIT, color=COLORS[0], linestyle="--", linewidth=1.2,
                      label=f"判定阈值 h={CUSUM_LIMIT:g}")
        right.fill_between(weekly.index, cusum, CUSUM_LIMIT,
                           where=cusum > CUSUM_LIMIT, color=COLORS[0], alpha=0.35)
        right.set_title(f"{name} · CUSUM 累积偏移", fontsize=13)
        right.set_ylabel("累积和")
        style_axes(right)
        right.legend(frameon=False, fontsize=9, loc="upper left")
        format_month_axis(left)
        format_month_axis(right)
    fig.suptitle("预警统计：六类情绪热力图与控制图诊断", fontsize=16, fontweight="bold")
    fig.text(
        0.01, 0.01,
        "注：偏差以当前周之前 8 周的稳健中位数与 MAD 标准化；热力图逐类情绪着色，"
        "竖虚线为主导情绪切换周；EWMA 平滑揭示短期突增，CUSUM 累积揭示持续偏移。",
        fontsize=9, color="#666666"
    )
    fig.subplots_adjust(top=0.93, bottom=0.07, left=0.07, right=0.99)
    save_figure(fig, "fig_alert_control.png")


def plot_stage_networks(stage_graphs, chinese_font):
    """分阶段高频词网络小图矩阵，颜色编码各阶段内部的卢万社区。"""
    count = len(stage_graphs)
    if not count:
        return
    columns = 2
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, 5.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, item in zip(axes, stage_graphs):
        graph = item["graph"]
        frequencies = item["frequencies"]
        community_of = item["community_of"]
        active = [word for word in graph if graph.degree(word) > 0]
        positions = (
            nx.spring_layout(
                graph.subgraph(active), seed=RANDOM_SEED,
                k=3.0 / np.sqrt(max(len(active), 1)), iterations=300, weight=None,
            ) if active else {}
        )
        freq = np.array([frequencies[word] for word in active], dtype=float)
        sizes = 200 + 1300 * np.sqrt(freq / (freq.max() or 1.0)) if len(active) else []
        active_communities = {community_of[word] for word in active}
        colors = [
            GRAPH_COLORS[(community_of[word] - 1) % len(GRAPH_COLORS)]
            for word in active
        ]
        # 只绘制有连边的词：孤立词会退化为底色小点，反而干扰阶段间对比。
        nx.draw_networkx_edges(
            graph.subgraph(active), positions, ax=ax,
            edge_color=COLORS[1], alpha=0.4, width=0.7,
        )
        nx.draw_networkx_nodes(
            graph.subgraph(active), positions, ax=ax, node_size=sizes,
            node_color=colors, alpha=0.92, linewidths=0.6, edgecolors="white",
        )
        nx.draw_networkx_labels(
            graph.subgraph(active), positions, ax=ax, font_family=chinese_font,
            font_size=8, font_color="#333333",
        )
        ax.set_title(
            f"{item['stage_name']}（{len(active)}节点/{graph.number_of_edges()}边/"
            f"{len(active_communities)}社区）",
            fontsize=11
        )
        ax.axis("off")
    for ax in axes[count:]:
        ax.axis("off")
    fig.suptitle("分阶段高频词共现网络演化", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "fig_cooc_stage_compare.png")
