"""TextCNN 与 BERT R-Drop 对比分析：测试集误差交集、分类对比、下游舆情敏感性。

用法：
    python model_train/sensitivity_analysis.py <WeiboAnalysis仓库路径>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESDIR = PROJECT_ROOT / "model_train" / "results_textcnn_d"
OUT = RESDIR / "sensitivity"
FIG = OUT / "figures"
LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
CN = {"angry": "愤怒", "fear": "恐惧", "happy": "开心", "neutral": "中性", "sad": "悲伤", "surprise": "惊讶"}
NEG = ["angry", "fear", "sad"]


def setup_plot_style():
    for cand in ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]:
        if any(f.name == cand for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("请传入 WeiboAnalysis 仓库路径")
    repo = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    bert_eval = json.loads(
        (repo / "bert_rdrop10_s42_results/model_train/out/member_results/eval_bert.json").read_text(encoding="utf-8")
    )
    tc_eval = json.loads((RESDIR / "eval_textcnn_d_s42.json").read_text(encoding="utf-8"))
    bert_pred = pd.read_csv(
        repo / "bert_rdrop10_s42_results/model_train/out/member_results/pred_bert_rdrop10_s42_test.csv",
        encoding="utf-8-sig",
    )
    tc_pred = pd.read_csv(RESDIR / "pred_textcnn_d_s42_test.csv", encoding="utf-8-sig")
    bert_weibo = pd.read_csv(
        repo / "bert_rdrop10_s42_results/model_train/out/weibocov_pred.csv",
        encoding="utf-8-sig",
        usecols=["_id", "created_at", "pred_label", "score"],
    )
    tc_weibo = pd.read_csv(
        RESDIR / "weibocov_pred_textcnn_d_s42.csv",
        encoding="utf-8-sig",
        usecols=["_id", "created_at", "pred_label", "score"],
    )

    # ---------- 1. 测试集指标与分类别对比 ----------
    metrics_rows = []
    for scope in ("overall", "usual", "virus"):
        for model_name, ev in (("bert_rdrop10_s42", bert_eval), ("textcnn_d_s42", tc_eval)):
            m = ev["test_metrics"][scope]
            metrics_rows.append(
                {
                    "scope": scope,
                    "model": model_name,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                }
            )
    pd.DataFrame(metrics_rows).to_csv(OUT / "test_metrics_compare.csv", index=False, encoding="utf-8-sig")

    per_class_rows = []
    for label in LABELS:
        b = bert_eval["test_metrics"]["overall"]["per_class"][label]
        t = tc_eval["test_metrics"]["overall"]["per_class"][label]
        per_class_rows.append(
            {
                "label": label,
                "support": b["support"],
                "bert_precision": b["precision"],
                "bert_recall": b["recall"],
                "bert_f1": b["f1"],
                "textcnn_precision": t["precision"],
                "textcnn_recall": t["recall"],
                "textcnn_f1": t["f1"],
                "delta_f1_bert_minus_textcnn": b["f1"] - t["f1"],
            }
        )
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(OUT / "test_per_class_compare.csv", index=False, encoding="utf-8-sig")

    fig, axis = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(LABELS))
    width = 0.36
    axis.bar(x - width / 2, per_class["bert_f1"], width, label="BERT R-Drop", color="#4C78A8")
    axis.bar(x + width / 2, per_class["textcnn_f1"], width, label="TextCNN", color="#F58518")
    for i, (bf1, tf1) in enumerate(zip(per_class["bert_f1"], per_class["textcnn_f1"])):
        axis.text(i - width / 2, bf1 + 0.012, f"{bf1:.3f}", ha="center", fontsize=8)
        axis.text(i + width / 2, tf1 + 0.012, f"{tf1:.3f}", ha="center", fontsize=8)
    axis.set_xticks(x, [f"{l}\n({CN[l]})" for l in LABELS])
    axis.set_ylim(0, 1)
    axis.set_ylabel("测试集F1")
    axis.set_title("BERT R-Drop与TextCNN分类别测试集F1对比")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIG / "per_class_f1_compare.png", dpi=150)
    plt.close(fig)

    # ---------- 2. 测试集误差交集 ----------
    merged = bert_pred[["id", "domain", "content", "true_label", "pred_label", "confidence"]].merge(
        tc_pred[["id", "domain", "pred_label", "confidence"]],
        on=["id", "domain"],
        suffixes=("_bert", "_textcnn"),
    )
    assert len(merged) == len(bert_pred) == len(tc_pred) == 8000
    assert (merged["true_label"] == tc_pred["true_label"]).all()
    merged["bert_correct"] = merged["pred_label_bert"] == merged["true_label"]
    merged["textcnn_correct"] = merged["pred_label_textcnn"] == merged["true_label"]

    def category(row):
        if row["bert_correct"] and row["textcnn_correct"]:
            return "both_correct"
        if row["bert_correct"] and not row["textcnn_correct"]:
            return "bert_only_correct"
        if not row["bert_correct"] and row["textcnn_correct"]:
            return "textcnn_only_correct"
        return "both_wrong"

    merged["error_group"] = merged.apply(category, axis=1)
    counts = merged["error_group"].value_counts().to_dict()
    overlap_summary = {
        "n_test": int(len(merged)),
        "both_correct": int(counts.get("both_correct", 0)),
        "both_wrong": int(counts.get("both_wrong", 0)),
        "bert_only_correct": int(counts.get("bert_only_correct", 0)),
        "textcnn_only_correct": int(counts.get("textcnn_only_correct", 0)),
        "label_agreement": float((merged["pred_label_bert"] == merged["pred_label_textcnn"]).mean()),
        "both_wrong_same_pred": int(
            ((merged["error_group"] == "both_wrong") & (merged["pred_label_bert"] == merged["pred_label_textcnn"])).sum()
        ),
    }
    (OUT / "test_error_overlap_summary.json").write_text(
        json.dumps(overlap_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    group_order = ["both_correct", "bert_only_correct", "textcnn_only_correct", "both_wrong"]
    by_class = pd.crosstab(merged["true_label"], merged["error_group"]).reindex(index=LABELS, columns=group_order, fill_value=0)
    by_class.to_csv(OUT / "test_error_overlap_by_class.csv", encoding="utf-8-sig")
    rows = []
    for group in group_order:
        rows.append({"group": group, "count": int(counts.get(group, 0)), "share": counts.get(group, 0) / len(merged)})
    pd.DataFrame(rows).to_csv(OUT / "test_error_overlap.csv", index=False, encoding="utf-8-sig")

    fig, axis = plt.subplots(figsize=(8, 4.4))
    colors = ["#54A24B", "#4C78A8", "#F58518", "#E45756"]
    names = ["两模型都对", "仅BERT对", "仅TextCNN对", "两模型都错"]
    bottom = np.zeros(len(LABELS))
    for group, color, name in zip(group_order, colors, names):
        vals = by_class[group].to_numpy()
        axis.bar(range(len(LABELS)), vals, bottom=bottom, color=color, label=name)
        bottom += vals
    for i, total in enumerate(bottom):
        axis.text(i, total + 25, str(int(total)), ha="center", fontsize=8)
    axis.set_xticks(range(len(LABELS)), [f"{l}\n({CN[l]})" for l in LABELS])
    axis.set_ylabel("测试样本数")
    axis.set_title("测试集误差交集（按真实类别，n=8,000）")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "test_error_overlap.png", dpi=150)
    plt.close(fig)

    hard = merged[merged["error_group"] == "both_wrong"].copy()
    hard_cols = ["id", "domain", "content", "true_label", "pred_label_bert", "pred_label_textcnn", "confidence_bert", "confidence_textcnn"]
    hard[hard_cols].sort_values("confidence_bert", ascending=False).to_csv(
        OUT / "hard_cases_both_wrong.csv", index=False, encoding="utf-8-sig"
    )
    # 两模型均误判时的预测一致性
    same_wrong = int((hard["pred_label_bert"] == hard["pred_label_textcnn"]).sum())
    both_wrong_by_class = hard["true_label"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    overlap_summary["both_wrong_by_class"] = {k: int(v) for k, v in both_wrong_by_class.items()}
    overlap_summary["both_wrong_same_pred_share"] = same_wrong / max(len(hard), 1)
    (OUT / "test_error_overlap_summary.json").write_text(
        json.dumps(overlap_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---------- 3. 下游舆情敏感性分析（12,000 条 Weibo-COV） ----------
    w = bert_weibo.merge(tc_weibo, on="_id", suffixes=("_bert", "_textcnn"))
    assert len(w) == 12000
    w["created_at"] = pd.to_datetime(w["created_at_bert"], errors="coerce")
    w["week_start"] = w["created_at"].dt.to_period("W-SAT").dt.start_time
    w["agreement"] = w["pred_label_bert"] == w["pred_label_textcnn"]

    transition = pd.crosstab(w["pred_label_bert"], w["pred_label_textcnn"]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    transition.to_csv(OUT / "weibocov_label_transition.csv", encoding="utf-8-sig")

    weekly_rows = []
    for week, g in w.groupby("week_start"):
        pb = g["pred_label_bert"].value_counts(normalize=True).reindex(LABELS, fill_value=0).to_numpy()
        pt = g["pred_label_textcnn"].value_counts(normalize=True).reindex(LABELS, fill_value=0).to_numpy()
        corr = float(np.corrcoef(pb, pt)[0, 1]) if len(pb) == 6 and np.std(pb) > 0 and np.std(pt) > 0 else np.nan
        neg_b = float(g["pred_label_bert"].isin(NEG).mean())
        neg_t = float(g["pred_label_textcnn"].isin(NEG).mean())
        weekly_rows.append(
            {
                "week_start": week.date().isoformat(),
                "n_posts": int(len(g)),
                "structure_corr": corr,
                "neg_ratio_bert": neg_b,
                "neg_ratio_textcnn": neg_t,
                "neg_ratio_diff": neg_t - neg_b,
                "dominant_bert": g["pred_label_bert"].value_counts().idxmax(),
                "dominant_textcnn": g["pred_label_textcnn"].value_counts().idxmax(),
                "same_dominant": g["pred_label_bert"].value_counts().idxmax()
                == g["pred_label_textcnn"].value_counts().idxmax(),
                "label_agreement": float(g["agreement"].mean()),
            }
        )
    weekly = pd.DataFrame(weekly_rows)
    weekly.to_csv(OUT / "weibocov_weekly_compare.csv", index=False, encoding="utf-8-sig")

    mask = weekly["n_posts"] >= 20
    wk = weekly[mask].copy()
    pearson_neg = float(wk["neg_ratio_bert"].corr(wk["neg_ratio_textcnn"]))
    spearman_neg = float(wk["neg_ratio_bert"].corr(wk["neg_ratio_textcnn"], method="spearman"))
    struct = wk["structure_corr"].dropna()
    top_div = wk.assign(abs_diff=wk["neg_ratio_diff"].abs()).sort_values("abs_diff", ascending=False).head(8)
    top_div_rows = [
        {
            "week_start": r.week_start,
            "n_posts": int(r.n_posts),
            "neg_ratio_bert": round(r.neg_ratio_bert, 4),
            "neg_ratio_textcnn": round(r.neg_ratio_textcnn, 4),
            "neg_ratio_diff": round(r.neg_ratio_diff, 4),
            "dominant_bert": r.dominant_bert,
            "dominant_textcnn": r.dominant_textcnn,
            "same_dominant": bool(r.same_dominant),
            "label_agreement": round(r.label_agreement, 4),
        }
        for r in top_div.itertuples()
    ]
    pd.DataFrame(top_div_rows).to_csv(OUT / "weibocov_divergent_weeks.csv", index=False, encoding="utf-8-sig")

    peak_bert = wk.sort_values("neg_ratio_bert", ascending=False).head(3)[["week_start", "neg_ratio_bert"]].to_dict("records")
    peak_tc = wk.sort_values("neg_ratio_textcnn", ascending=False).head(3)[["week_start", "neg_ratio_textcnn"]].to_dict("records")
    sensitivity_summary = {
        "n_weibo": int(len(w)),
        "label_agreement": float(w["agreement"].mean()),
        "label_distribution_bert": {k: int(v) for k, v in w["pred_label_bert"].value_counts().reindex(LABELS, fill_value=0).items()},
        "label_distribution_textcnn": {k: int(v) for k, v in w["pred_label_textcnn"].value_counts().reindex(LABELS, fill_value=0).items()},
        "weeks_total": int(len(weekly)),
        "weeks_min20": int(mask.sum()),
        "structure_corr_mean": float(struct.mean()),
        "structure_corr_median": float(struct.median()),
        "structure_corr_min": float(struct.min()),
        "structure_corr_p10": float(struct.quantile(0.10)),
        "neg_ratio_pearson": pearson_neg,
        "neg_ratio_spearman": spearman_neg,
        "neg_ratio_mean_diff": float(wk["neg_ratio_diff"].mean()),
        "neg_ratio_mae": float(wk["neg_ratio_diff"].abs().mean()),
        "neg_ratio_max_abs_diff": float(wk["neg_ratio_diff"].abs().max()),
        "dominant_agreement_weeks": int(wk["same_dominant"].sum()),
        "dominant_agreement_ratio": float(wk["same_dominant"].mean()),
        "label_agreement_weekly_mean": float(wk["label_agreement"].mean()),
        "peak_weeks_bert": peak_bert,
        "peak_weeks_textcnn": peak_tc,
        "top_divergent_weeks": top_div_rows,
    }
    (OUT / "weibocov_sensitivity_summary.json").write_text(
        json.dumps(sensitivity_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 图：周度负面占比对比
    plot_weekly = weekly[weekly["n_posts"] >= 20].copy()
    dates = pd.to_datetime(plot_weekly["week_start"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax1.plot(dates, plot_weekly["neg_ratio_bert"], marker="o", ms=3, label="BERT R-Drop", color="#4C78A8")
    ax1.plot(dates, plot_weekly["neg_ratio_textcnn"], marker="o", ms=3, label="TextCNN", color="#F58518")
    ax1.set_ylabel("负面情绪占比")
    ax1.set_title("周度负面情绪占比：BERT R-Drop与TextCNN（周样本≥20）")
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.bar(dates, plot_weekly["neg_ratio_diff"], width=5, color="#E45756")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("TextCNN − BERT")
    ax2.set_xlabel("周起始日期")
    ax2.grid(axis="y", alpha=0.3)
    max_row = plot_weekly.loc[plot_weekly["neg_ratio_diff"].abs().idxmax()]
    ax1.annotate(
        f"最大差异周{max_row['week_start']}",
        xy=(pd.Timestamp(max_row["week_start"]), max(max_row["neg_ratio_bert"], max_row["neg_ratio_textcnn"])),
        xytext=(10, 15),
        textcoords="offset points",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8},
    )
    fig.tight_layout()
    fig.savefig(FIG / "weibocov_weekly_negative_ratio.png", dpi=150)
    plt.close(fig)

    # 图：六类情绪每周占比对比
    for label in LABELS:
        w[f"is_{label}_bert"] = w["pred_label_bert"] == label
        w[f"is_{label}_textcnn"] = w["pred_label_textcnn"] == label
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, label in zip(axes.ravel(), LABELS):
        series = []
        for _, g in w.groupby("week_start"):
            if len(g) >= 20:
                series.append((g["created_at"].min(), g[f"is_{label}_bert"].mean(), g[f"is_{label}_textcnn"].mean()))
        s = pd.DataFrame(series, columns=["date", "bert", "textcnn"]).sort_values("date")
        ax.plot(s["date"], s["bert"], lw=1.6, label="BERT R-Drop", color="#4C78A8")
        ax.plot(s["date"], s["textcnn"], lw=1.6, label="TextCNN", color="#F58518")
        ax.set_title(f"{label}（{CN[label]}）")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("六类情绪周度占比变化（周样本≥20）")
    fig.tight_layout()
    fig.savefig(FIG / "weibocov_weekly_emotion_shares.png", dpi=150)
    plt.close(fig)

    # 图：周度情绪结构相关系数
    fig, axis = plt.subplots(figsize=(10, 3.8))
    axis.plot(pd.to_datetime(wk["week_start"]), wk["structure_corr"], marker="o", ms=3, color="#54A24B")
    axis.axhline(sensitivity_summary["structure_corr_mean"], color="#E45756", ls="--", lw=1, label=f"均值{sensitivity_summary['structure_corr_mean']:.3f}")
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("相关系数")
    axis.set_xlabel("周起始日期")
    axis.set_title("周度六类情绪结构相关系数（BERT R-Drop vs TextCNN，周样本≥20）")
    axis.grid(alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIG / "weibocov_weekly_structure_corr.png", dpi=150)
    plt.close(fig)

    # 图：标签转移矩阵（行归一化）
    row_sum = transition.sum(axis=1).replace(0, 1)
    norm = transition.div(row_sum, axis=0)
    fig, axis = plt.subplots(figsize=(6.5, 5.5))
    im = axis.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(6), LABELS, rotation=30)
    axis.set_yticks(range(6), LABELS)
    axis.set_xlabel("TextCNN 预测标签")
    axis.set_ylabel("BERT R-Drop 预测标签")
    axis.set_title("12,000条微博标签转移矩阵（行归一化）")
    for i in range(6):
        for j in range(6):
            v = norm.iloc[i, j]
            axis.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "weibocov_label_transition_heatmap.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: v for k, v in overlap_summary.items() if k != "both_wrong_by_class"}, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in sensitivity_summary.items() if k not in ("top_divergent_weeks",)}, ensure_ascii=False, indent=2))
    print("输出目录：", OUT)


if __name__ == "__main__":
    main()
