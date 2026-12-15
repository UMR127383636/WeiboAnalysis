# -*- coding: utf-8 -*-
"""微博舆情情绪分析系统（Streamlit 单页应用）。

启动（在交接包目录下）：
    python -m streamlit run opinion_monitor/app.py
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app_core import (
    BERT_RESULTS_READY,
    EMOTION_CN,
    EMOTION_COLORS,
    GRAPH_COLORS,
    LABELS,
    NEGATIVE_LABELS,
    alerts_for,
    all_stats_for,
    cooccurrence_for,
    emotion_totals,
    filter_base,
    filtered_csv,
    FIGURE_DIR,
    load_base,
    load_metrics,
    load_stage_network_summary,
    load_stage_quality,
    load_stages,
    load_topics,
    predict_texts,
    stats_for,
    top_words_for,
)

FONT = "Microsoft YaHei, SimHei, Noto Sans CJK SC, sans-serif"
SEQ = ["#FDF9F6", "#F6D8D2", "#E8A49E", "#C46A66"]

st.set_page_config(page_title="微博舆情情绪分析系统", layout="wide")

st.markdown(
    """
    <style>
    /* 隐藏 Streamlit 默认顶栏：右上角菜单（重播/设定/打印/录屏/关于/开发者选项/清除缓存）与运行状态 */
    #MainMenu, footer, header[data-testid="stHeader"],
    [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
    .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1280px;}
    .stApp {background: #FBFAF9;}
    h1, h2, h3 {font-family: "Microsoft YaHei", sans-serif;}
    [data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #F1E6E3;
        border-radius: 12px; padding: 12px 14px;}
    [data-testid="stMetricValue"] {font-size: 1.35rem;}
    [data-testid="stMetricLabel"] {font-size: 0.8rem; color: #8A6F6B;}
    .app-title {font-size: 21px; font-weight: 600; color: #7A3B38; margin: 0 0 2px;}
    .app-sub {font-size: 12px; color: #8A7570; margin-bottom: 14px;}
    .badge {display: inline-block; padding: 6px 16px; border-radius: 999px;
            font-size: 18px; font-weight: 600; color: #4A3A37;}
    .hint {font-size: 13px; color: #7A6A66; line-height: 1.7;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig, height=380, margin=None, **kwargs):
    title = kwargs.pop("title", None)
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=margin or dict(l=12, r=12, t=40, b=12),
        font=dict(family=FONT, size=12),
        hoverlabel=dict(font_family=FONT),
        **kwargs,
    )
    if title:
        fig.update_layout(
            title=dict(text=title, font=dict(size=14), x=0, xanchor="left", y=0.98)
        )
    return fig


PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "zoom2d", "pan2d", "select2d", "lasso2d",
        "zoomIn2d", "zoomOut2d", "autoScale2d", "resetScale2d",
        "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines",
    ],
}


def show_chart(fig):
    """只保留下载图片按钮，隐藏缩放、框选等其余工具栏按钮。"""
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------------- 单条推理


def render_predict():
    examples = [
        "终于解封了，太开心了！",
        "真的很担心家人的安全。",
        "今天公布了最新疫情数据。",
    ]
    st.markdown("#### 输入文本")
    cols = st.columns(len(examples))
    for column, example in zip(cols, examples):
        if column.button(example, use_container_width=True, key=f"example_{example}"):
            st.session_state["predict_text"] = example

    text = st.text_area(
        "待分析文本",
        key="predict_text",
        height=110,
        placeholder="输入一条微博或评论，模型将输出六类情绪概率",
        label_visibility="collapsed",
    )
    left, right = st.columns([1, 3])
    analyze = left.button("开始分析", type="primary", use_container_width=True)
    if right.button("清空历史", use_container_width=False):
        st.session_state["history"] = []
        st.session_state.pop("last_result", None)

    if analyze:
        stripped = (text or "").strip()
        if not stripped:
            st.warning("请先输入文本。")
        else:
            with st.spinner("模型推理中…首次调用需要加载模型，约 10–20 秒"):
                result = predict_texts((stripped,))[0]
            st.session_state["last_result"] = result
            history = st.session_state.setdefault("history", [])
            history.insert(0, result)
            del history[8:]

    result = st.session_state.get("last_result")
    if result:
        label = result["label"]
        probs = pd.Series(result["probs"]).sort_values(ascending=False)
        gap = probs.iloc[0] - probs.iloc[1]

        st.markdown("#### 分析结果")
        badge_color = EMOTION_COLORS[label]
        st.markdown(
            f'<span class="badge" style="background:{badge_color}">'
            f'{EMOTION_CN[label]} · {label}</span>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("置信度", f"{result['score']:.1%}")
        m2.metric("次高类别", f"{EMOTION_CN[probs.index[1]]}")
        m3.metric("与次高差距", f"{gap:.1%}")

        if result["score"] < 0.5:
            st.warning("置信度偏低，六类分布较为分散，建议结合原文人工复核。")
        elif gap < 0.15:
            st.info("前两类概率接近，模型对该文本存在一定歧义判断。")

        chart = go.Figure(go.Bar(
            x=probs.values,
            y=[EMOTION_CN[name] for name in probs.index],
            orientation="h",
            marker_color=[EMOTION_COLORS[name] for name in probs.index],
            text=[f"{v:.1%}" for v in probs.values],
            textposition="outside",
            hovertemplate="%{y}：%{x:.2%}<extra></extra>",
        ))
        chart.update_xaxes(tickformat=".0%", range=[0, 1.12], title="概率")
        chart.update_yaxes(autorange="reversed")
        show_chart(
            style_fig(chart, height=320, showlegend=False, title="六类情绪概率分布")
        )

    with st.expander("批量推理与导出"):
        raw = st.text_area("每行一条文本", key="batch_text", height=140)
        if st.button("批量分析", key="batch_run"):
            lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
            if not lines:
                st.warning("请至少输入一行文本。")
            elif len(lines) > 200:
                st.warning("单次最多 200 条，请分批分析。")
            else:
                rows = []
                progress = st.progress(0.0, text=f"正在推理 0/{len(lines)}")
                step = 20
                for i in range(0, len(lines), step):
                    chunk = lines[i:i + step]
                    rows.extend(predict_texts(tuple(chunk)))
                    done = min(len(lines), i + step)
                    progress.progress(done / len(lines), text=f"正在推理 {done}/{len(lines)}")
                progress.empty()
                table = pd.DataFrame([
                    {
                        "文本": row["text"],
                        "情绪": EMOTION_CN[row["label"]],
                        "标签": row["label"],
                        "置信度": round(row["score"], 4),
                    }
                    for row in rows
                ])
                # 结果与导出内容留在会话中，切换页面或重跑时无需重新推理和编码。
                st.session_state["batch_table"] = table
                st.session_state["batch_csv"] = csv_bytes(table)

        table = st.session_state.get("batch_table")
        if table is not None:
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button(
                "下载结果 CSV", st.session_state.get("batch_csv", b""),
                "batch_emotion.csv", "text/csv",
            )

    history = st.session_state.get("history")
    if history:
        with st.expander(f"最近分析记录（{len(history)} 条）", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {
                        "文本": row["text"],
                        "情绪": EMOTION_CN[row["label"]],
                        "置信度": round(row["score"], 4),
                    }
                    for row in history
                ]),
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------- 看板


def render_kpis(df):
    columns = st.columns(4)
    columns[0].metric("样本数", f"{len(df):,}")
    negative = df["pred_label"].isin(NEGATIVE_LABELS).mean() if len(df) else 0.0
    columns[1].metric("负向情绪占比", f"{negative:.1%}")
    if len(df):
        dominant = df["pred_label"].value_counts().idxmax()
        columns[2].metric("主导情绪", EMOTION_CN[dominant])
        columns[3].metric("覆盖周数", f"{df['week_start'].nunique()}")
    else:
        columns[2].metric("主导情绪", "—")
        columns[3].metric("覆盖周数", "0")


def render_trend(df, start, end, labels, keyword):
    freq_label = st.radio("聚合粒度", ["按周", "按月"], horizontal=True, key="freq")
    freq = "W" if freq_label == "按周" else "M"
    stats = stats_for(start, end, tuple(labels), keyword, freq)
    if stats.empty:
        st.info("当前筛选条件下没有数据。")
        return
    compare = st.checkbox("叠加全量数据对照", value=False)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if compare:
        base = all_stats_for(freq)
        fig.add_trace(
            go.Scatter(
                x=base.index, y=base["n_posts"], name="全量发文量",
                line=dict(color="#DCDDE1", width=2, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>全量 %{y} 条<extra></extra>",
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Bar(
            x=stats.index, y=stats["n_posts"], name="当前筛选发文量",
            marker_color="#E8A49E",
            hovertemplate="%{x|%Y-%m-%d}<br>%{y} 条<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=stats.index, y=stats["negative_ratio"], name="负向情绪占比",
            line=dict(color="#C46A66", width=2.4), mode="lines+markers",
            marker=dict(size=5),
            hovertemplate="%{x|%Y-%m-%d}<br>负向 %{y:.1%}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="发文量（条）", secondary_y=False)
    fig.update_yaxes(title_text="负向占比", tickformat=".0%", secondary_y=True, rangemode="tozero")
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
    )
    show_chart(style_fig(
        fig, height=430, title=f"{freq_label}发文量与负向情绪",
        margin=dict(l=12, r=12, t=50, b=95),
    ))

    area = go.Figure()
    for label in LABELS:
        area.add_trace(go.Scatter(
            x=stats.index, y=stats[label], name=EMOTION_CN[label], stackgroup="one",
            line=dict(width=0.6, color=EMOTION_COLORS[label]),
            fillcolor=EMOTION_COLORS[label],
            hovertemplate="%{x|%Y-%m-%d}<br>" + EMOTION_CN[label] + " %{y:.1%}<extra></extra>",
        ))
    area.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.20, x=0),
    )
    area.update_yaxes(tickformat=".0%", range=[0, 1], title="情绪占比")
    show_chart(style_fig(
        area, height=420, title="六类情绪构成演化",
        margin=dict(l=12, r=12, t=50, b=90),
    ))

    totals = emotion_totals(df)
    table = totals.copy()
    table["ratio"] = (table["ratio"] * 100).map(lambda v: f"{v:.2f}%")
    table = table.rename(columns={"emotion": "情绪", "label": "标签", "count": "条数", "ratio": "占比"})
    st.markdown("**情绪分布明细**")
    st.dataframe(table[["情绪", "标签", "条数", "占比"]], use_container_width=True, hide_index=True)


def render_stages(df):
    stages = load_stages()
    if stages.empty:
        st.info("尚未生成阶段结果，请先运行 timeline/run_timeline.py。")
        return
    quality = load_stage_quality()
    start, end = df["created_at"].min(), df["created_at"].max()
    inside = stages[
        (pd.to_datetime(stages["end_date"]) >= start) & (pd.to_datetime(stages["start_date"]) <= end)
    ]
    st.caption(
        "阶段由发文量与六类情绪分布做精确最优分割（与 PELT 同目标），阶段数由 BIC 在 2–8 之间选择，"
        "bootstrap 段内残差重抽样用于检验边界稳定性。"
    )
    stability = quality["stability"]
    selected = stability[stability["variant"] == "bic_selected"] if not stability.empty else stability
    c1, c2, c3 = st.columns(3)
    c1.metric("阶段数", len(stages))
    if not selected.empty:
        c2.metric("边界稳定性 ARI", f"{selected.iloc[0]['ari_mean']:.3f}",
                  help="bootstrap 重抽样与基准划分的调整兰德指数，1 表示边界完全一致")
        c3.metric("ARI 95% 区间",
                  f"[{selected.iloc[0]['ari_low']:.3f}, {selected.iloc[0]['ari_high']:.3f}]")
    else:
        c2.metric("边界稳定性 ARI", "—")
        c3.metric("ARI 95% 区间", "—")
    st.caption(f"当前筛选落入 {len(inside)} 个阶段。")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = [SEQ[min(i + 1, len(SEQ) - 1)] for i in range(len(stages))]
    fig.add_trace(go.Bar(
        x=[f"阶段{i + 1}" for i in range(len(stages))],
        y=stages["n_posts"], marker_color=colors,
        text=stages["n_posts"], textposition="outside", name="发文量",
        customdata=stages["stage_name"],
        hovertemplate="%{customdata}<br>%{y} 条<extra></extra>",
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=[f"阶段{i + 1}" for i in range(len(stages))],
        y=stages["negative_ratio"], mode="lines+markers+text",
        text=[f"{v:.1%}" for v in stages["negative_ratio"]],
        textposition="top center", name="负向占比",
        line=dict(color="#C46A66", width=2.4), marker=dict(size=9),
        hovertemplate="负向 %{y:.1%}<extra></extra>",
    ), secondary_y=True)
    fig.update_yaxes(title_text="发文量（条）", secondary_y=False)
    fig.update_yaxes(title_text="负向占比", tickformat=".0%", secondary_y=True, rangemode="tozero")
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
    )
    show_chart(style_fig(
        fig, height=400, title="事件阶段概览",
        margin=dict(l=12, r=12, t=50, b=80),
    ))

    view = stages.rename(columns={
        "stage_index": "编号", "stage_name": "阶段", "start_date": "开始", "end_date": "结束",
        "n_weeks": "周数", "n_posts": "发文量", "mean_volume": "周均发文量",
        "negative_ratio": "负向占比", "dominant_topic": "主导话题/高频词",
    }).copy()
    view["负向占比"] = (view["负向占比"] * 100).map(lambda v: f"{v:.2f}%")
    view["周均发文量"] = view["周均发文量"].map(lambda v: f"{v:.1f}")
    st.dataframe(
        view[["编号", "阶段", "开始", "结束", "周数", "发文量", "周均发文量", "负向占比", "主导话题/高频词"]],
        use_container_width=True, hide_index=True,
    )
    st.download_button("下载阶段表", csv_bytes(stages), "stages.csv", "text/csv")

    selection = quality["selection"]
    if not selection.empty:
        with st.expander("阶段数选择依据（BIC / 滚动预测误差）", expanded=False):
            table = selection.rename(columns={
                "n_stages": "阶段数", "sse": "组内平方和", "bic": "BIC",
                "cv_mse": "滚动预测误差", "min_mean_gap": "相邻阶段最小距离",
                "delta_bic": "ΔBIC", "selected": "BIC 选中",
            })
            table["组内平方和"] = table["组内平方和"].map(lambda v: f"{v:.1f}")
            table["BIC"] = table["BIC"].map(lambda v: f"{v:.1f}")
            table["ΔBIC"] = table["ΔBIC"].map(lambda v: f"{v:.1f}")
            table["滚动预测误差"] = table["滚动预测误差"].map(lambda v: f"{v:.3f}")
            table["相邻阶段最小距离"] = table["相邻阶段最小距离"].map(lambda v: f"{v:.2f}")
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.caption(
                "BIC 越小越好；ΔBIC 大于 10 通常视为对更少阶段的有力支持。"
                "滚动预测误差为扩张窗口下用末段均值预测未来 6 周的误差，仅作参考。"
            )

    alternative = quality["alternative"]
    if not alternative.empty:
        with st.expander("四阶段事件时间线（敏感性划分，未获 BIC 支持）", expanded=False):
            alt = alternative.rename(columns={
                "stage_index": "编号", "stage_name": "阶段", "start_date": "开始",
                "end_date": "结束", "n_weeks": "周数", "n_posts": "发文量",
                "mean_volume": "周均发文量", "negative_ratio": "负向占比",
                "dominant_topic": "主导话题/高频词",
            }).copy()
            alt["负向占比"] = (alt["负向占比"] * 100).map(lambda v: f"{v:.2f}%")
            alt["周均发文量"] = alt["周均发文量"].map(lambda v: f"{v:.1f}")
            st.dataframe(
                alt[["编号", "阶段", "开始", "结束", "周数", "发文量", "周均发文量", "负向占比", "主导话题/高频词"]],
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "按事件时间线固定四段可与报告叙事对应，但其 ΔBIC 约 57，"
                "说明样本不足以把疫情期再拆为多段；该表只用于对照，不作为统计结论。"
            )
            st.download_button(
                "下载四阶段敏感性表", csv_bytes(alternative),
                "stages_k4_sensitivity.csv", "text/csv",
            )


def render_alerts(df, start, end, labels, keyword):
    st.caption(
        "六类情绪各自建立滚动分位阈值（不再只合并成负向一条线），"
        "并叠加 STL 去季节、EWMA/CUSUM 控制图与 BH 多重校正；"
        "当周样本量低于历史中位数一半时跳过，全部参数可调，调整后立即重算。"
    )
    c1, c2, c3 = st.columns(3)
    window = c1.slider("历史窗口（周）", 4, 16, 8, key="alert_window")
    min_history = c2.slider("最少历史周", 2, 8, 4, key="alert_min_history")
    quantile = c3.slider("分位数", 0.70, 0.99, 0.90, 0.01, key="alert_quantile")

    alerts = alerts_for(
        start, end, tuple(labels), keyword, window, min_history, quantile
    )
    if alerts.empty:
        st.info("当前筛选条件下未触发预警，或可用历史周数不足。")
        return
    type_labels = {
        "weekly_volume": "发文量异常",
        "negative_emotion": "负向合计异常",
        "emotion_structure": "情绪结构异常",
        "emotion_shift": "主导情绪切换",
    }
    type_labels.update(
        {f"emotion_{label}": f"{EMOTION_CN[label]}占比异常" for label in LABELS}
    )
    options = [key for key in type_labels if key in set(alerts["alert_type"])]
    kinds = st.multiselect(
        "预警类型", options, default=options,
        format_func=lambda v: type_labels.get(v, v),
        key="alert_kinds",
    )
    shown = alerts[alerts["alert_type"].isin(kinds)]
    st.metric("命中预警", f"{len(shown)} 条", help="当前筛选与参数下的预警条数")
    if shown.empty:
        st.info("当前类型筛选下没有预警记录。")
        return

    view = shown.copy()
    view["alert_type"] = view["alert_type"].map(type_labels).fillna(view["alert_type"])
    view["dominant"] = view["dominant"].map(EMOTION_CN).fillna(view["dominant"])
    view["date"] = pd.to_datetime(view["date"]).dt.strftime("%Y-%m-%d")

    def format_value(row, column):
        indicator = row["indicator"]
        if indicator == "n_posts":
            return f"{row[column]:.0f}"
        return f"{row[column]:.1%}"

    view["value"] = view.apply(lambda r: format_value(r, "value"), axis=1)
    view["threshold"] = view.apply(lambda r: format_value(r, "threshold"), axis=1)
    view["severity"] = view["severity"].map({"high": "高", "medium": "中", "low": "低"})
    view["q_value"] = view["q_value"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    view["z_score"] = view["z_score"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    view["source"] = view["source"].map(
        lambda s: " + ".join(
            {"quantile": "历史分位", "ewma": "EWMA", "cusum": "CUSUM", "rule": "结构规则"}
            .get(part, part)
            for part in str(s).split("+") if part
        ) or "—"
    )
    view = view.rename(columns={
        "date": "周起始", "alert_type": "类型", "value": "实际值", "threshold": "阈值",
        "z_score": "稳健 z", "q_value": "q 值（BH）", "severity": "严重度",
        "source": "触发来源", "n_posts": "当周条数", "dominant": "主导情绪",
        "breadth": "同周偏离情绪数",
    })
    st.dataframe(
        view[[
            "周起始", "类型", "实际值", "阈值", "稳健 z", "q 值（BH）",
            "严重度", "触发来源", "主导情绪", "同周偏离情绪数", "当周条数",
        ]],
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "六类情绪各自做基线，占比类指标需同时越过分位阈值且稳健 z≥2 才计入；"
        "q 值为对全部周×指标同时检验做 Benjamini-Hochberg 校正后的结果，"
        "严重度按 q≤0.01 / q≤0.05 / 其余划分，同周有 3 类及以上情绪同时偏离时上调一级；"
        "“主导情绪切换”行的阈值为切换前该情绪占比。"
    )
    st.download_button("下载预警表", csv_bytes(shown), "alerts.csv", "text/csv")

    options = [
        f"{row.date} · {type_labels.get(row.alert_type, row.alert_type)} · "
        f"{row.value:.3f}"
        for row in shown.itertuples()
    ]
    chosen = st.selectbox("查看某条预警的归因与代表样本", options, index=0)
    record = shown.iloc[options.index(chosen)]
    driver_words = [word for word in str(record["drivers"]).split("、") if word]
    if driver_words:
        scores = [float(value) for value in str(record["driver_z"]).split(";") if value]
        driver_fig = go.Figure(go.Bar(
            x=scores, y=driver_words, orientation="h",
            marker_color=SEQ[3],
            hovertemplate="%{y}：z=%{x:.2f}<extra></extra>",
        ))
        driver_fig.update_yaxes(autorange="reversed", title_text="驱动词")
        driver_fig.update_xaxes(title_text="对数比 z 值")
        show_chart(style_fig(
            driver_fig, height=240, showlegend=False,
            title="该周相对其余样本的高频驱动词（log-odds）",
            margin=dict(l=12, r=12, t=44, b=12),
        ))
    if pd.notna(record.get("wilson_low")):
        st.caption(
            f"该类情绪占比的 Wilson 95% 区间：[{record['wilson_low']:.1%}, {record['wilson_high']:.1%}]，"
            "用于判断上升是否超出小样本抽样波动。"
        )
    ids = [token for token in str(record["sample_id"]).split(";") if token]
    samples = df[df["_id"].isin(ids)]
    for row in samples.itertuples():
        st.markdown(
            f"**{row.created_at:%Y-%m-%d %H:%M}** · {EMOTION_CN.get(row.pred_label, row.pred_label)}"
            f" · 置信度 {row.confidence:.1%} · 互动 {row.engagement}"
        )
        st.info(row.content[:300] + ("…" if len(row.content) > 300 else ""))


def network_figure(nodes, edges):
    graph = nx.Graph()
    graph.add_nodes_from(nodes["word"])
    for row in edges.itertuples():
        graph.add_edge(row.source, row.target, weight=row.weight)
    active = [n for n in graph if graph.degree(n) > 0]
    isolated = [n for n in graph if graph.degree(n) == 0]
    positions = (
        nx.spring_layout(
            graph.subgraph(active), seed=42,
            k=3.0 / np.sqrt(max(len(active), 1)), iterations=250, weight=None,
        )
        if active else {}
    )
    for i, word in enumerate(isolated):
        positions[word] = (float(np.linspace(-0.9, 0.9, len(isolated))[i]), -1.25)

    edge_x, edge_y = [], []
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines", hoverinfo="none",
        line=dict(width=0.8, color="#C7CEEA"), showlegend=False,
    ))
    freq = dict(zip(nodes["word"], nodes["freq"]))
    degree = dict(zip(nodes["word"], nodes["degree"]))
    community = dict(zip(nodes["word"], nodes["community"]))
    pagerank = dict(zip(nodes["word"], nodes["pagerank"]))
    max_freq = max(freq.values()) if freq else 1
    communities = sorted(set(community.values()))
    color_map = {
        value: GRAPH_COLORS[(value - 1) % len(GRAPH_COLORS)] for value in communities
    }
    figure.add_trace(go.Scatter(
        x=[positions[w][0] for w in graph.nodes],
        y=[positions[w][1] for w in graph.nodes],
        mode="markers+text",
        text=list(graph.nodes),
        textposition="middle center",
        textfont=dict(size=9, family=FONT, color="#4A3A37"),
        marker=dict(
            size=[12 + 32 * np.sqrt(freq[w] / max_freq) for w in graph.nodes],
            color=[color_map[community[w]] for w in graph.nodes],
            line=dict(width=1, color="white"),
        ),
        customdata=[
            [freq[w], degree[w], community[w], pagerank[w]] for w in graph.nodes
        ],
        hovertemplate=(
            "%{text}<br>词频 %{customdata[0]}<br>连接度 %{customdata[1]}"
            "<br>社区 %{customdata[2]}<br>PageRank %{customdata[3]:.4f}<extra></extra>"
        ),
        showlegend=False,
    ))
    # 用空轨迹生成社区图例；节点颜色只编码社区，面积仍编码词频。
    for value in communities:
        members = [word for word in graph.nodes if community[word] == value]
        figure.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=9, color=color_map[value]),
            name=f"社区{value}（{len(members)}词）",
            hoverinfo="skip",
        ))
    figure.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.02, x=0, font=dict(size=11)),
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return style_fig(figure, height=560, margin=dict(l=6, r=6, t=40, b=6))


def render_network(df, start, end, labels, keyword):
    st.caption("网络随左侧筛选条件重建；参数调整后即时刷新，可缩放、拖拽和悬停查看词频与连接度。")
    c1, c2, c3 = st.columns(3)
    top_n = c1.slider("节点数 Top N", 20, 80, 50, 5, key="net_top_n")
    window = c2.slider("共现窗口", 3, 8, 5, key="net_window")
    min_weight = c3.slider("最小共现次数", 2, 20, 5, key="net_min_weight")

    nodes, edges, threshold = cooccurrence_for(
        start, end, tuple(labels), keyword, top_n, window, min_weight
    )
    if nodes.empty:
        st.info("当前筛选条件下没有可用的词。")
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("节点", len(nodes))
    m2.metric("边", len(edges))
    m3.metric("边权阈值", threshold)
    m4.metric("社区数", int(nodes["community"].nunique()))
    if edges.empty:
        st.warning("当前参数下没有边，请降低最小共现次数或扩大筛选范围。")
        return
    show_chart(network_figure(nodes, edges))

    with st.expander("社区结构与中心性", expanded=False):
        table = nodes.sort_values(
            ["community", "pagerank"], ascending=[True, False]
        ).rename(columns={
            "word": "词", "freq": "词频", "degree": "连接度",
            "weighted_degree": "加权连接度", "betweenness": "介数中心性",
            "pagerank": "PageRank", "community": "社区",
        })
        table["介数中心性"] = table["介数中心性"].map(lambda v: f"{v:.4f}")
        table["PageRank"] = table["PageRank"].map(lambda v: f"{v:.4f}")
        st.dataframe(
            table[["社区", "词", "词频", "连接度", "加权连接度", "介数中心性", "PageRank"]],
            use_container_width=True, hide_index=True, height=320,
        )
        st.caption(
            "社区由卢万算法按加权边划分；PageRank 反映词在网络中的影响力，"
            "介数中心性高说明该词是不同话题群之间的桥接词。"
        )

    with st.expander("分阶段网络演化", expanded=False):
        summary = load_stage_network_summary()
        if summary.empty:
            st.info("尚未生成分阶段网络，请先运行 run_timeline.py。")
        else:
            display = summary.rename(columns={
                "stage_index": "编号", "stage_name": "阶段", "n_posts": "条数",
                "nodes": "节点", "edges": "边", "communities": "社区数",
                "modularity": "模块度", "density": "密度", "edge_threshold": "边权阈值",
                "jaccard_prev": "与上阶段词集重合度", "top_pagerank": "核心词（PageRank Top5）",
            })
            for column in ("模块度", "密度", "与上阶段词集重合度"):
                display[column] = display[column].map(
                    lambda v: f"{v:.3f}" if pd.notna(v) else "—"
                )
            st.dataframe(
                display[["编号", "阶段", "条数", "节点", "边", "社区数", "模块度",
                         "与上阶段词集重合度", "核心词（PageRank Top5）"]],
                use_container_width=True, hide_index=True,
            )
            chart = FIGURE_DIR / "fig_cooc_stage_compare.png"
            if chart.exists():
                st.image(str(chart), use_column_width=True)
            st.caption(
                "各阶段独立建网、独立检测社区，因此社区编号在阶段之间不可直接对应；"
                "词集重合度（Jaccard）衡量相邻阶段高频词结构的延续性。"
            )

    left, right = st.columns([2, 1])
    with left.expander("高频词排行"):
        words = top_words_for(start, end, tuple(labels), keyword, 20)
        bar = go.Figure(go.Bar(
            x=words["count"], y=words["word"], orientation="h",
            marker_color=SEQ[2], hovertemplate="%{y}：%{x} 次<extra></extra>",
        ))
        bar.update_yaxes(autorange="reversed")
        show_chart(style_fig(bar, height=460, showlegend=False))
    with right:
        st.markdown("**导出**")
        st.download_button("下载节点表", csv_bytes(nodes), "cooc_nodes.csv", "text/csv")
        st.download_button("下载边表", csv_bytes(edges), "cooc_edges.csv", "text/csv")


def render_samples(df, start, end, labels, keyword):
    c1, c2 = st.columns([1, 1])
    sort_by = c1.selectbox(
        "排序", ["时间（新→旧）", "互动量（高→低）", "置信度（高→低）"], key="sample_sort"
    )
    page_size = c2.selectbox("每页条数", [10, 20, 50, 100], index=1, key="sample_size")
    ordered = df.copy()
    if sort_by.startswith("互动量"):
        ordered = ordered.sort_values(["engagement", "confidence"], ascending=False)
    elif sort_by.startswith("置信度"):
        ordered = ordered.sort_values("confidence", ascending=False)
    else:
        ordered = ordered.sort_values("created_at", ascending=False)
    pages = max(1, int(np.ceil(len(ordered) / page_size)))
    page = st.number_input("页码", 1, pages, 1, key="sample_page") if pages > 1 else 1
    chunk = ordered.iloc[(page - 1) * page_size: page * page_size]

    table = chunk[["created_at", "content", "pred_label", "confidence", "engagement"]].copy()
    table["pred_label"] = table["pred_label"].map(EMOTION_CN)
    table["created_at"] = table["created_at"].dt.strftime("%Y-%m-%d %H:%M")
    table = table.rename(columns={
        "created_at": "时间", "content": "正文", "pred_label": "情绪",
        "confidence": "置信度", "engagement": "互动量",
    })
    st.dataframe(
        table, use_container_width=True, hide_index=True,
        column_config={
            "正文": st.column_config.TextColumn(width="large"),
            "置信度": st.column_config.NumberColumn(format="%.2f"),
        },
        height=460,
    )
    st.caption(f"共 {len(ordered):,} 条，第 {page}/{pages} 页")

    chosen = st.selectbox(
        "查看单条全文", chunk["_id"].tolist(),
        format_func=lambda i: f"{i} · {chunk.set_index('_id').at[i, 'content'][:40]}…",
        key="sample_detail",
    ) if len(chunk) else None
    if chosen:
        row = chunk[chunk["_id"] == chosen].iloc[0]
        st.markdown(
            f"**{row['created_at']:%Y-%m-%d %H:%M}** · {EMOTION_CN[row['pred_label']]}"
            f" · 置信度 {row['confidence']:.1%} · 点赞 {row['like_num']} / "
            f"转发 {row['repost_num']} / 评论 {row['comment_num']}"
        )
        st.info(row["content"])

    st.download_button(
        "下载当前筛选结果 CSV",
        filtered_csv(start, end, tuple(labels), keyword),
        "weibo_filtered.csv",
        "text/csv",
    )


TOPIC_COLORS = [
    "#FFB3AB", "#C7CEEA", "#FFE0A3", "#A8C8E8",
    "#B5E3C9", "#E8A49E", "#DCDDE1", "#F6D8D2",
]


def topic_labels(topics):
    if topics["names"].empty:
        return {}
    return dict(zip(topics["names"]["topic_id"], topics["names"]["topic_name"]))


def render_overview(df, topics):
    total = len(df)
    negative = df["pred_label"].isin(NEGATIVE_LABELS).mean() if total else 0.0
    emotion = topics["emotion"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("微博样本", f"{total:,}", help="微博条数")
    if total:
        first, last = df["created_at"].min(), df["created_at"].max()
        months = (last.to_period("M") - first.to_period("M")).n + 1
        c2.metric(
            "时间跨度", f"{months} 个月",
            help=f"数据范围：{first:%Y-%m-%d} 至 {last:%Y-%m-%d}",
        )
    c3.metric("负向占比", f"{negative:.1%}", help="愤怒 + 恐惧 + 悲伤")
    c4.metric("识别话题", f"{emotion['topic_id'].nunique() if not emotion.empty else 0}")

    left, right = st.columns([1, 1.2])
    totals = emotion_totals(df)
    donut = go.Figure(go.Pie(
        labels=totals["emotion"], values=totals["count"], hole=0.55, sort=False,
        marker=dict(colors=[EMOTION_COLORS[l] for l in totals["label"]]),
        textinfo="label+percent", textposition="inside",
    ))
    donut.add_annotation(text=f"{total:,}<br>条微博", showarrow=False, font=dict(size=13))
    with left:
        show_chart(style_fig(donut, height=320, title="六类情绪构成", showlegend=False))

    with right:
        if emotion.empty:
            st.info("未找到话题结果。")
        else:
            share = emotion.sort_values("n_posts")
            bar = go.Figure(go.Bar(
                x=share["n_posts"],
                y=share["topic_id"].map(topic_labels(topics)),
                orientation="h",
                marker_color=[TOPIC_COLORS[i % len(TOPIC_COLORS)] for i in range(len(share))],
                text=[f"{v:,}" for v in share["n_posts"]], textposition="outside",
            ))
            bar.update_yaxes(automargin=True)
            bar.update_xaxes(range=[0, share["n_posts"].max() * 1.18])
            show_chart(style_fig(
                bar, height=320, title="话题分布", showlegend=False,
                margin=dict(l=12, r=12, t=50, b=12),
            ))

    stages = load_stages()
    if not stages.empty:
        view = stages.rename(columns={
            "stage_name": "阶段", "start_date": "开始", "end_date": "结束",
            "n_posts": "条数", "negative_ratio": "负向占比", "dominant_topic": "主导话题",
        })
        if "负向占比" in view:
            view["负向占比"] = view["负向占比"].map(lambda v: f"{v:.1%}")
        st.dataframe(view, hide_index=True, use_container_width=True)

    st.caption(
        "数据为 2019-12 至 2020-12 的 12,000 条微博抽样；情绪由 BERT 对正文推理得到，"
        "话题由在线 LDA 划分。统计描述的是本样本的表达特征，不代表全网规模。"
    )


def render_topic_analysis(df, topics):
    emotion = topics["emotion"]
    if emotion.empty:
        st.info("未找到话题结果文件。")
        return
    names = topic_labels(topics)
    labelled = emotion.copy()
    labelled["topic_name"] = labelled["topic_id"].map(names)
    st.caption(
        "话题由在线 LDA 划分（按 c_v 一致性选择主题数）；比率为该话题内微博的预测情绪构成。"
        "本页基于全量样本，不受“舆情看板”的筛选影响。"
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("可分配微博", f"{int(labelled['n_posts'].sum()):,} 条")
    c2.metric("话题数", f"{len(labelled)} 个")
    largest = labelled.loc[labelled["n_posts"].idxmax()]
    c3.metric("最大话题占比", f"{largest['n_posts'] / labelled['n_posts'].sum():.1%}")
    st.caption(f"最大话题：{largest['topic_name']}（{int(largest['n_posts']):,} 条）")

    left, right = st.columns([1, 1.25])
    share = labelled.sort_values("n_posts")
    bar = go.Figure(go.Bar(
        x=share["n_posts"], y=share["topic_name"], orientation="h",
        marker_color=[TOPIC_COLORS[i % len(TOPIC_COLORS)] for i in range(len(share))],
        text=[f"{v:,}" for v in share["n_posts"]], textposition="outside",
    ))
    bar.update_yaxes(automargin=True)
    bar.update_xaxes(range=[0, share["n_posts"].max() * 1.18])
    with left:
        show_chart(style_fig(
            bar, height=340, title="话题规模", showlegend=False,
            margin=dict(l=12, r=12, t=50, b=12),
        ))

    z = labelled[LABELS].to_numpy()
    heat = go.Figure(go.Heatmap(
        z=z,
        x=[EMOTION_CN[l] for l in LABELS],
        y=labelled["topic_name"],
        colorscale=[[0, "#FDF9F6"], [0.5, "#F6D8D2"], [1, "#C46A66"]],
        zmin=0, zmax=1,
        text=[[f"{v:.0%}" for v in row] for row in z],
        texttemplate="%{text}", textfont=dict(size=11),
        colorbar=dict(title="占比", tickformat=".0%"),
    ))
    heat.update_yaxes(automargin=True)
    with right:
        show_chart(style_fig(
            heat, height=340, title="话题 × 情绪构成", showlegend=False,
            margin=dict(l=12, r=12, t=50, b=40),
        ))

    month = topics["month"]
    lines = go.Figure()
    for tid, name in names.items():
        part = month[month["topic_id"] == tid].sort_values("month")
        if part.empty:
            continue
        lines.add_trace(go.Scatter(
            x=part["month"], y=part["share_in_month"], mode="lines+markers",
            name=name, line=dict(width=2),
        ))
    lines.update_yaxes(tickformat=".0%")
    show_chart(style_fig(
        lines, height=380, title="各话题逐月占比",
        legend=dict(orientation="h", yanchor="top", y=-0.28, x=0),
        margin=dict(l=12, r=12, t=50, b=110),
    ))

    st.markdown("#### 话题详情")
    options = labelled.sort_values("n_posts", ascending=False)["topic_id"].tolist()
    tid = st.selectbox("选择话题", options, format_func=lambda i: names.get(i, str(i)))
    row = labelled[labelled["topic_id"] == tid].iloc[0]

    left, right = st.columns([1, 1.4])
    emo = go.Figure(go.Bar(
        x=[EMOTION_CN[l] for l in LABELS], y=[row[l] for l in LABELS],
        marker_color=[EMOTION_COLORS[l] for l in LABELS],
        text=[f"{row[l]:.0%}" for l in LABELS], textposition="outside",
    ))
    emo.update_yaxes(tickformat=".0%", range=[0, 1.0], dtick=0.2)
    with left:
        show_chart(style_fig(
            emo, height=330, showlegend=False,
            title=f"{names.get(tid)} · {int(row['n_posts']):,} 条",
            margin=dict(l=12, r=12, t=50, b=40),
        ))

    keywords = topics["keywords"]
    part = keywords[keywords["topic_id"] == tid].nsmallest(15, "rank").sort_values("weight")
    kw_bar = go.Figure(go.Bar(
        x=part["weight"], y=part["keyword"], orientation="h",
        marker_color=TOPIC_COLORS[2],
    ))
    kw_bar.update_yaxes(automargin=True)
    with right:
        show_chart(style_fig(
            kw_bar, height=330, title="主题关键词（后验权重）", showlegend=False,
            margin=dict(l=12, r=12, t=50, b=12),
        ))

    if st.checkbox("显示关键词词云", value=False, key=f"wordcloud_{tid}"):
        image = FIGURE_DIR / f"fig_wordcloud_topic{int(tid):02d}.png"
        if image.exists():
            st.image(str(image), caption=f"{names.get(tid)} · 关键词词云")

    coherence = topics["coherence"]
    if not coherence.empty:
        best = coherence.loc[coherence["coherence_c_v"].idxmax()]
        st.caption(
            f"主题数按 c_v 一致性选择为 K={int(best['k'])}（一致性 {best['coherence_c_v']:.3f}）。"
            "词云按关键词后验权重绘制；受样本量与转发重复影响，部分话题为混合议题，命名仅供参考。"
        )


def render_dashboard():
    df_all = load_base()
    min_day = df_all["created_at"].min().date()
    max_day = df_all["created_at"].max().date()

    with st.sidebar:
        st.markdown("### 筛选条件")
        start = st.date_input(
            "开始日期", value=min_day, min_value=min_day, max_value=max_day,
            key="filter_start",
        )
        end = st.date_input(
            "截止日期", value=max_day, min_value=min_day, max_value=max_day,
            key="filter_end",
        )
        if start > end:
            st.warning("开始日期晚于截止日期，已自动交换。")
            start, end = end, start
        labels = st.multiselect(
            "情绪类别", LABELS, default=LABELS,
            format_func=lambda v: f"{EMOTION_CN[v]}（{v}）",
        )
        keyword = ""
        st.caption("日期与情绪筛选会同时作用于指标卡、趋势、预警、网络和样本列表。")

    df = filter_base(df_all, start, end, labels, keyword)
    st.caption(f"数据区间 {start} 至 {end} · 原始样本 {len(df_all):,} 条 · 当前筛选 {len(df):,} 条")
    render_kpis(df)
    if df.empty:
        st.warning("当前条件下没有数据，请放宽筛选。")
        return

    # 只渲染当前选中的视图，避免每次交互都重算全部标签页内容。
    view = st.radio(
        "分析视图",
        ["时序趋势", "事件阶段", "预警监控", "共现网络", "样本浏览"],
        horizontal=True,
        label_visibility="collapsed",
        key="dash_view",
    )
    if view == "时序趋势":
        render_trend(df, start, end, labels, keyword)
    elif view == "事件阶段":
        render_stages(df)
    elif view == "预警监控":
        render_alerts(df, start, end, labels, keyword)
    elif view == "共现网络":
        render_network(df, start, end, labels, keyword)
    else:
        render_samples(df, start, end, labels, keyword)


def main():
    st.markdown(
        '<div class="app-title">微博舆情情绪分析系统</div>'
        '<div class="app-sub">BERT 六类情绪推理 · 话题挖掘 · 时序看板 · 动态预警 · 共现网络</div>',
        unsafe_allow_html=True,
    )
    metrics = load_metrics() if BERT_RESULTS_READY else {}
    with st.sidebar:
        st.markdown("### 功能")
        page = st.radio(
            "页面",
            ["系统概览", "情绪推理", "话题分析", "舆情看板"],
            label_visibility="collapsed",
        )
        st.divider()
        if metrics:
            st.markdown("**BERT R-Drop（seed 42）测试集表现**")
            st.metric("Macro-F1", f"{metrics.get('macro_f1', 0):.4f}")
            st.metric("准确率", f"{metrics.get('accuracy', 0):.1%}")
        st.divider()
        st.markdown(
            '<div class="hint">情绪标签由 BERT 对正文推理得到；'
            "看板统计基于 12000 条抽样微博，不代表全网规模。</div>",
            unsafe_allow_html=True,
        )

    if not BERT_RESULTS_READY and page != "情绪推理":
        st.error("BERT R-Drop 新版统计尚未完整生成。请运行 rebuild_timeline_bert.py 后重启；系统不会读取旧版统计结果。")
        st.stop()
    if page == "系统概览":
        render_overview(load_base(), load_topics())
    elif page == "情绪推理":
        render_predict()
    elif page == "话题分析":
        render_topic_analysis(load_base(), load_topics())
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
