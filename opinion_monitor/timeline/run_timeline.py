# -*- coding: utf-8 -*-
"""成员5分析入口：编排时序统计、预警、阶段、共现网络和绘图。

在交接包根目录或任意目录运行：
    python opinion_monitor/timeline/run_timeline.py

唯一输入为 model_train/out/weibocov_pred.csv，不修改原始预测文件。
"""
import os
import numpy as np

from alert_analysis import build_alerts
from cooc_analysis import build_cooccurrence, build_stage_networks
from data_processing import build_weekly_stats, clean_tokens, load_input
from plotting import (
    configure_plotting,
    plot_alert_control,
    plot_cooccurrence,
    plot_stage_networks,
    plot_stages,
    plot_weekly_emotion,
    plot_weekly_volume,
)
from settings import (
    BH_ALPHA,
    FIGURE_DIR,
    LABELS,
    NETWORK_TOP_N,
    STAGE_MIN_WEEKS,
    TIMELINE_DIR,
)
from stage_analysis import build_stages


def validate_outputs(df, weekly, alerts, stages, graph, stage_summary):
    if int(weekly["n_posts"].sum()) != len(df):
        raise AssertionError("周级统计的微博总数与输入不一致")
    expected_weeks = (weekly.index.max() - weekly.index.min()).days // 7 + 1
    if len(weekly) != expected_weeks:
        raise AssertionError("周级日期索引不连续")
    nonzero = weekly["n_posts"] > 0
    sums = weekly[LABELS].sum(axis=1)
    if not np.allclose(sums[nonzero], 1.0, atol=1e-8) or not np.allclose(sums[~nonzero], 0.0):
        raise AssertionError("六类情绪周占比未通过归一化校验")
    if not alerts.empty:
        over_threshold = alerts["value"] > alerts["threshold"]
        control_only = (
            alerts["source"].str.contains("ewma|cusum", regex=True)
            & (alerts["q_value"] <= BH_ALPHA)
        )
        # 主导情绪切换是规则型事件，不依赖“超过分位阈值”这一条件。
        rule_shift = alerts["alert_type"] == "emotion_shift"
        if not (over_threshold | control_only | rule_shift).all():
            raise AssertionError("预警记录既未超过分位阈值，也无通过校正的控制图信号")
        if not alerts["severity"].isin({"high", "medium", "low"}).all():
            raise AssertionError("预警严重度取值非法")
        if not alerts["dominant"].isin(LABELS).all():
            raise AssertionError("预警记录缺少主导情绪标注")
    if int(stages["n_posts"].sum()) != len(df):
        raise AssertionError("阶段统计未完整覆盖输入数据")
    if not (stages["n_weeks"] >= STAGE_MIN_WEEKS).all():
        raise AssertionError("存在周数少于最小约束的阶段")
    if len(stage_summary) != len(stages):
        raise AssertionError("分阶段网络数量与阶段数不一致")
    if len(graph) != NETWORK_TOP_N:
        raise AssertionError("共现网络节点数不是Top50")


def main():
    if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
        raise SystemExit("Use python rebuild_timeline_bert.py to regenerate verified BERT statistics.")
    TIMELINE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    chinese_font = configure_plotting()
    df = load_input()
    documents = clean_tokens(df)
    weekly = build_weekly_stats(df)

    alerts, history = build_alerts(df, weekly, documents)
    stages, n_stages, stability = build_stages(df, weekly, documents)
    graph, frequencies, edge_threshold, nodes, community_of, modularity = build_cooccurrence(
        documents
    )
    stage_summary, stage_graphs = build_stage_networks(df, documents, stages)

    plot_weekly_volume(weekly, alerts, history)
    plot_weekly_emotion(weekly)
    plot_stages(weekly, stages)
    plot_alert_control(weekly, history, alerts)
    plot_cooccurrence(
        graph, frequencies, chinese_font, edge_threshold, community_of, modularity
    )
    plot_stage_networks(stage_graphs, chinese_font)
    validate_outputs(df, weekly, alerts, stages, graph, stage_summary)

    empty_weeks = int((weekly["n_posts"] == 0).sum())
    print(f"完成：{len(df)} 条微博，{len(weekly)} 个连续自然周，空周 {empty_weeks} 个。")
    print(
        f"预警 {len(alerts)} 条（高 {int((alerts['severity'] == 'high').sum())}），"
        f"阶段 {len(stages)} 个（BIC 选择 K={n_stages}，"
        f"bootstrap ARI={stability['ari_mean']:.3f}"
        f"[{stability['ari_low']:.3f}, {stability['ari_high']:.3f}]）；"
        f"网络节点 {len(graph)} 个、边 {graph.number_of_edges()} 条、"
        f"社区 {nodes['community'].nunique()} 个（模块度 {modularity:.3f}）。"
    )
    print("阶段边界：")
    print(stages[["stage_name", "start_date", "end_date", "n_posts", "negative_ratio"]].to_string(index=False))
    print(f"输出目录：{TIMELINE_DIR}")
    print(f"图表目录：{FIGURE_DIR}")


if __name__ == "__main__":
    main()
