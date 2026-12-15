# -*- coding: utf-8 -*-
"""成员5分析的路径、算法参数和统一配色。"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = CODE_DIR.parent.parent
ANALYSIS_ROOT = Path(os.environ.get("EMOPULSE_ANALYSIS_ROOT", str(PACKAGE_DIR / "bert_rdrop10_s42_results")))
MONITOR_DIR = ANALYSIS_ROOT / "opinion_monitor"
TIMELINE_DIR = MONITOR_DIR / "timeline"
INPUT_CSV = ANALYSIS_ROOT / "model_train/out/weibocov_pred.csv"
STOPWORDS_CSV = PACKAGE_DIR / "data/dict/stopwords_topic_current.txt"
FIGURE_DIR = MONITOR_DIR / "figures"
TOPIC_DIR = MONITOR_DIR / "topic"

LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
NEGATIVE_LABELS = ["angry", "fear", "sad"]
COLORS = ["#FFB3AB", "#C7CEEA", "#FFE0A3", "#DCDDE1", "#A8C8E8", "#B5E3C9"]
SEQ_COLORS = ["#FDF9F6", "#F6D8D2", "#E8A49E", "#C46A66"]
# 卢万社区与阶段网络需要比六类情绪更多的类别色，沿用同一马卡龙色系扩展。
GRAPH_COLORS = [
    "#FFB3AB", "#C7CEEA", "#FFE0A3", "#A8C8E8", "#B5E3C9", "#E8A49E",
    "#DCDDE1", "#F6D8D2", "#B9B0D8", "#F1D3B3", "#9FD8CB", "#D8C3A5",
]

# 预警：滚动分位规则保留为基线，并叠加 STL 去季节、EWMA 与 CUSUM 控制图。
ALERT_WINDOW = 8
ALERT_MIN_HISTORY = 4
ALERT_QUANTILE = 0.90
STL_PERIOD = 4
EWMA_LAMBDA = 0.30
EWMA_LIMIT = 3.0
CUSUM_SLACK = 0.5
CUSUM_LIMIT = 4.0
BH_ALPHA = 0.05
WILSON_Z = 1.96
# 六类情绪独立监测：每类情绪占比各自建基线，而非只合并成一条负向合计。
# 占比类指标波动小，仅越过分位阈值不够，还要求稳健 z 达到阈值才判为异常。
EMOTION_MIN_Z = 2.0
# 单周样本量低于该值时占比极不稳定（曾出现 1 条微博即 100% 的周），不参与基线与检验。
ALERT_MIN_POSTS = 20
# 同一周有若干类情绪同时显著偏离时，说明不是单一情绪的偶发波动，需升级严重度。
BREADTH_MEDIUM = 3
BREADTH_HIGH = 5
# 主导情绪切换：新主导需比原主导高出该幅度并连续保持若干周，才认定为切换。
DOMINANT_SHIFT_MARGIN = 0.05
DOMINANT_PERSIST_WEEKS = 3
ALERT_TYPE_CN = {
    "weekly_volume": "发文量异常",
    "negative_emotion": "负向合计异常",
    "emotion_structure": "情绪结构异常",
    "emotion_shift": "主导情绪切换",
}

# 预警归因：对数比（log-odds with informative Dirichlet prior，Monroe 等 2008）。
DRIVER_TOP_N = 5
DRIVER_MIN_COUNT = 3
DRIVER_PRIOR = 500.0

# 阶段：PELT 同目标的 L2 最优分割，阶段数由 BIC 选择，bootstrap 评估边界稳定性。
STAGE_K_MIN = 2
STAGE_K_MAX = 8
STAGE_MIN_WEEKS = 4
STAGE_PRIOR_STRENGTH = 20.0
STAGE_BOOTSTRAP = 200
STAGE_BOOTSTRAP_CI = 0.95

NETWORK_TOP_N = 50
STAGE_NETWORK_TOP_N = 20
COOC_WINDOW = 5
MIN_EDGE_WEIGHT = 5
EDGE_QUANTILE = 0.90
RANDOM_SEED = 42

EXTRA_STOPWORDS = {
    "转发", "理由", "微博", "视频", "全文", "超话", "网页", "链接",
    "http", "https", "www", "com", "cn", "t", "展开", "收起",
    "日", "月", "年", "时", "中", "心", "新", "更", "说", "做", "例",
    # 否定词与程度词只影响情绪判断，而情绪已由模型基于 content 给出；
    # 它们在本模块只用于共现网络和高频词，保留会挤占 Top50，故按停用词处理。
    # 其中“没”“真的”不在合并停用词表内，需在此补充。
    "没", "真的",
}
STAGE_NAMES = [
    "疫情前常态议题",
    "疫情显现与关注切换",
    "集中暴发与应急防控",
    "恢复过渡与常态化防控",
]

# The final merged topic stopword table is the only filter.
EXTRA_STOPWORDS = set()
