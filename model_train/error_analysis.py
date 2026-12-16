"""模型测试集误差分析：分类别错误、Top 混淆对、文本长度、置信度与可靠性。

用法（项目根目录）：
    python model_train/error_analysis.py
    python model_train/error_analysis.py --pred model_train/out/member_results/pred_R05_test.csv --name roberta_R05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_train.common import (  # noqa: E402
    LABELS,
    compute_metrics,
    setup_console,
    setup_matplotlib,
)

LENGTH_BINS = [0, 10, 20, 30, 45, 60, 96, 10**6]
LENGTH_LABELS = ["0-10", "11-20", "21-30", "31-45", "46-60", "61-96", "97+"]
CONF_BINS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试集误差分析")
    parser.add_argument("--pred", type=Path, default=None, help="预测结果 CSV")
    parser.add_argument("--test", type=Path, default=PROJECT_ROOT / "data" / "clean" / "smp_test.csv")
    parser.add_argument("--name", type=str, default=None, help="模型名，用于输出文件命名")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=None)
    return parser.parse_args()


def resolve_defaults(args: argparse.Namespace) -> None:
    if args.pred is None:
        for candidate in (
            PROJECT_ROOT / "model_train" / "results_textcnn_d" / "pred_textcnn_d_s42_test.csv",
            PROJECT_ROOT / "model_train" / "results" / "pred_textcnn_test.csv",
            PROJECT_ROOT / "model_train" / "out" / "member_results" / "pred_textcnn_test.csv",
        ):
            if candidate.exists():
                args.pred = candidate
                break
        if args.pred is None:
            raise SystemExit("未找到默认预测文件，请用 --pred 指定")
    if args.name is None:
        stem = args.pred.stem
        args.name = stem.replace("pred_", "").replace("_test", "") or "model"
    if args.out_dir is None:
        parent = args.pred.parent
        args.out_dir = parent.parent / "error_analysis" if parent.name == "member_results" else parent / "error_analysis"
    if args.fig_dir is None:
        args.fig_dir = (PROJECT_ROOT / "model_train" / "results_textcnn_d" / "figures"
                        if args.pred.parent.name == "results_textcnn_d" else PROJECT_ROOT / "report" / "figures")


def load_frames(pred_path: Path, test_path: Path):
    pred = pd.read_csv(pred_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    if len(pred) != len(test):
        raise SystemExit(f"预测行数 {len(pred)} 与测试集 {len(test)} 不一致")

    meta_cols = [c for c in ("id", "domain", "label", "tokens_textcnn_d", "tokens_filtered", "tokens", "content") if c in test.columns]
    if "id" in pred.columns and "id" in test.columns:
        meta = test[meta_cols]
        keys = ["id", "domain"] if "domain" in pred.columns and "domain" in meta.columns else ["id"]
        frame = pred.merge(meta, on=keys, how="left", suffixes=("", "_test"))
        if frame["label"].isna().any():
            raise SystemExit("按 id 合并测试集失败")
        frame["true_label"] = frame.get("true_label", frame["label"])
    else:
        frame = pred.copy()
        for column in ("domain", "tokens_textcnn_d", "tokens_filtered", "tokens", "content"):
            if column in test.columns:
                frame[column] = test[column].values
        if "true_label" not in frame.columns and "label" in test.columns:
            frame["true_label"] = test["label"].values

    if "true_label" not in frame.columns:
        raise SystemExit("预测文件缺少 true_label，无法做误差分析")
    frame["text"] = frame["text"].astype(str) if "text" in frame.columns else frame["content"].astype(str)
    frame["domain"] = frame.get("domain", pd.Series(["all"] * len(frame)))
    tokens_col = next((c for c in ("tokens_textcnn_d", "tokens_filtered", "tokens") if c in frame.columns), "")
    frame["n_tokens"] = (
        frame[tokens_col].fillna("").astype(str).str.split().str.len()
        if tokens_col in frame.columns
        else frame["text"].str.len()
    )
    return frame


def display_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    setup_console()
    args = parse_args()
    resolve_defaults(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    display_name = {
        "textcnn": "TextCNN",
        "textcnn_d_s42": "TextCNN",
        "roberta_r05": "RoBERTa R05",
        "bert": "BERT",
    }.get(args.name.lower(), args.name)
    frame = load_frames(args.pred, args.test)
    frame["is_error"] = frame["true_label"] != frame["pred_label"]
    n = len(frame)
    errors = int(frame["is_error"].sum())
    accuracy = float(1 - errors / n)

    overall = compute_metrics(frame["true_label"].tolist(), frame["pred_label"].tolist())
    confusion = overall["confusion_matrix"]
    cm_frame = pd.DataFrame(confusion, index=LABELS, columns=LABELS)

    per_class = []
    for index, label in enumerate(LABELS):
        support = int(confusion[index].sum())
        correct = int(confusion[index, index])
        per_class.append(
            {
                "label": label,
                "support": support,
                "correct": correct,
                "errors": support - correct,
                "error_rate": (support - correct) / support if support else 0.0,
                "recall": correct / support if support else 0.0,
                "precision": overall["per_class"][label]["precision"],
                "f1": overall["per_class"][label]["f1"],
            }
        )
    per_class_frame = pd.DataFrame(per_class).sort_values("error_rate", ascending=False)
    per_class_frame.to_csv(args.out_dir / f"per_class_errors_{args.name}.csv", index=False, encoding="utf-8-sig")

    pairs = []
    for i, true_label in enumerate(LABELS):
        for j, pred_label in enumerate(LABELS):
            if i != j and confusion[i, j] > 0:
                pairs.append(
                    {
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "count": int(confusion[i, j]),
                        "share_of_true": confusion[i, j] / max(int(confusion[i].sum()), 1),
                    }
                )
    pairs_frame = pd.DataFrame(pairs).sort_values("count", ascending=False)
    pairs_frame.to_csv(args.out_dir / f"top_confusions_{args.name}.csv", index=False, encoding="utf-8-sig")

    domain_rows = []
    for domain in sorted(frame["domain"].dropna().unique()):
        subset = frame[frame["domain"] == domain]
        domain_rows.append(
            {
                "domain": domain,
                "n": len(subset),
                "errors": int(subset["is_error"].sum()),
                "error_rate": float(subset["is_error"].mean()),
            }
        )
    domain_frame = pd.DataFrame(domain_rows)
    domain_frame.to_csv(args.out_dir / f"domain_errors_{args.name}.csv", index=False, encoding="utf-8-sig")

    frame["length_bin"] = pd.cut(frame["n_tokens"], bins=LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True)
    length_frame = (
        frame.groupby("length_bin", observed=False)
        .agg(n=("is_error", "size"), errors=("is_error", "sum"), mean_confidence=("confidence", "mean"))
        .reset_index()
    )
    length_frame["error_rate"] = length_frame["errors"] / length_frame["n"].replace(0, np.nan)
    length_frame.to_csv(args.out_dir / f"length_errors_{args.name}.csv", index=False, encoding="utf-8-sig")

    frame["conf_bin"] = pd.cut(frame["confidence"], bins=CONF_BINS, labels=False, include_lowest=True)
    reliability = (
        frame.groupby("conf_bin")
        .agg(n=("is_error", "size"), accuracy=("is_error", lambda values: 1 - values.mean()), mean_confidence=("confidence", "mean"))
        .reset_index()
    )
    reliability["gap"] = (reliability["mean_confidence"] - reliability["accuracy"]).abs()
    reliability["label"] = reliability["conf_bin"].map(
        lambda value: f"[{CONF_BINS[int(value)]:.1f},{CONF_BINS[int(value) + 1]:.1f})"
    )
    reliability.to_csv(args.out_dir / f"reliability_{args.name}.csv", index=False, encoding="utf-8-sig")
    ece = float((reliability["n"] / n * reliability["gap"]).sum())

    correct_conf = frame.loc[~frame["is_error"], "confidence"]
    error_conf = frame.loc[frame["is_error"], "confidence"]
    high_conf_errors = int(((frame["is_error"]) & (frame["confidence"] >= 0.9)).sum())

    misclassified = frame[frame["is_error"]].copy()
    misclassified["prob_true"] = misclassified.apply(
        lambda row: row.get(f"prob_{row['true_label']}", np.nan), axis=1
    )
    misclassified["prob_pred"] = misclassified.apply(
        lambda row: row.get(f"prob_{row['pred_label']}", np.nan), axis=1
    )
    columns = [c for c in ["id", "domain", "text", "n_tokens", "true_label", "pred_label", "confidence", "prob_true", "prob_pred"] if c in misclassified.columns]
    misclassified = misclassified.sort_values("confidence", ascending=False)[columns]
    misclassified.to_csv(args.out_dir / f"misclassified_{args.name}.csv", index=False, encoding="utf-8-sig")

    plt = setup_matplotlib()
    normalized = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(LABELS)), LABELS, rotation=30)
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.set_xlabel("预测标签")
    axis.set_ylabel("真实标签")
    axis.set_title(f"{display_name}归一化混淆矩阵（行=真实）")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            axis.text(j, i, f"{normalized[i, j]:.2f}", ha="center", va="center",
                      color="white" if normalized[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"error_analysis_{args.name}_confusion.png", dpi=150)
    plt.close(fig)

    top_pairs = pairs_frame.head(10).iloc[::-1]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.barh([f"{row.true_label}→{row.pred_label}" for row in top_pairs.itertuples()], top_pairs["count"], color="#4C78A8")
    axis.set_xlabel("误判条数")
    axis.set_title(f"{display_name} Top 10混淆对")
    for index, value in enumerate(top_pairs["count"]):
        axis.text(value + max(top_pairs["count"]) * 0.01, index, str(int(value)), va="center", fontsize=8)
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"error_analysis_{args.name}_top_confusions.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(length_frame["length_bin"].astype(str), length_frame["error_rate"], color="#F58518")
    axis.set_ylim(0, 1)
    axis.set_xlabel("文本长度（词）")
    axis.set_ylabel("错误率")
    axis.set_title(f"{display_name}错误率随文本长度变化")
    for index, row in length_frame.iterrows():
        if row["n"]:
            axis.text(index, row["error_rate"] + 0.02, f"{row['error_rate']:.2f}\n(n={int(row['n'])})", ha="center", fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"error_analysis_{args.name}_length.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.hist(correct_conf, bins=np.linspace(0, 1, 21), alpha=0.6, label="预测正确", color="#54A24B")
    axis.hist(error_conf, bins=np.linspace(0, 1, 21), alpha=0.6, label="预测错误", color="#E45756")
    axis.set_xlabel("置信度")
    axis.set_ylabel("样本数")
    axis.set_title(f"{display_name}正确/错误样本的置信度分布")
    axis.legend()
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"error_analysis_{args.name}_confidence.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.5, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="理想")
    axis.plot(reliability["mean_confidence"], reliability["accuracy"], marker="o", label=args.name)
    axis.set_xlabel("平均置信度")
    axis.set_ylabel("实际准确率")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(f"{display_name}可靠性图(ECE={ece:.3f})")
    axis.legend()
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.fig_dir / f"error_analysis_{args.name}_reliability.png", dpi=150)
    plt.close(fig)

    worst = per_class_frame.iloc[0]
    best = per_class_frame.iloc[-1]
    top_pair = pairs_frame.iloc[0] if len(pairs_frame) else None
    top_pair_label = (
        f"{top_pair['true_label']} → {top_pair['pred_label']}（{int(top_pair['count'])} 条，占该类 {top_pair['share_of_true']:.2%}）"
        if top_pair is not None else "无"
    )
    domain_note = "；".join(
        f"{row.domain} 错误率 {row.error_rate:.2%}" for row in domain_frame.itertuples()
    )
    longest = length_frame.dropna(subset=["error_rate"]).sort_values("error_rate", ascending=False).iloc[0]
    shortest = length_frame.dropna(subset=["error_rate"]).sort_values("error_rate", ascending=True).iloc[0]

    report = f"""# {display_name} 测试集误差分析

- 预测文件：`{display_path(args.pred)}`
- 测试集：`{display_path(args.test)}`
- 样本数：{n}；正确 {n - errors}；错误 {errors}；错误率 **{errors / n:.2%}**；准确率 **{accuracy:.4f}**

## 1. 分类别错误

| 类别 | 支持数 | 错误数 | 错误率 | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {row.label} | {row.support} | {row.errors} | {row.error_rate:.2%} | {row.recall:.3f} | {row.precision:.3f} | {row.f1:.3f} |"
        for row in per_class_frame.itertuples()
    ) + f"""

最高错误率：**{worst.label}（{worst.error_rate:.2%}，{worst.errors}/{worst.support}）**；
最低错误率：**{best.label}（{best.error_rate:.2%}）**。

## 2. Top 10 混淆对

| 真实 → 预测 | 条数 | 占该类比例 |
|---|---:|---:|
""" + "\n".join(
        f"| {row.true_label} → {row.pred_label} | {row.count} | {row.share_of_true:.2%} |"
        for row in pairs_frame.head(10).itertuples()
    ) + f"""

最大混淆：**{top_pair_label}**。

## 3. 分领域

| 领域 | 样本数 | 错误数 | 错误率 |
|---|---:|---:|---:|
""" + "\n".join(
        f"| {row.domain} | {row.n} | {row.errors} | {row.error_rate:.2%} |"
        for row in domain_frame.itertuples()
    ) + f"""

{domain_note}。

## 4. 文本长度与错误

| 长度（词） | 样本数 | 错误数 | 错误率 | 平均置信度 |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {row.length_bin} | {int(row.n)} | {int(row.errors)} | {row.error_rate:.2%} | {row.mean_confidence:.3f} |"
        for row in length_frame.itertuples() if row.n
    ) + f"""

错误率最高：**{longest['length_bin']}（{longest['error_rate']:.2%}）**；
最低：**{shortest['length_bin']}（{shortest['error_rate']:.2%}）**。
注意：长度中位数为 {frame['n_tokens'].median():.0f} 词，极长文本占比很小，应结合样本数解读。

## 5. 置信度与可靠性

- 正确样本平均置信度：**{correct_conf.mean():.3f}**；错误样本平均置信度：**{error_conf.mean():.3f}**
- 高置信度（≥0.9）但仍判错：**{high_conf_errors} 条**，占全部错误 {high_conf_errors / max(errors, 1):.2%}
- 期望校准误差 ECE：**{ece:.3f}**（越接近 0 越好；正值表示置信度偏高）

| 置信度区间 | 样本数 | 实际准确率 | 平均置信度 | 偏差 |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {row.label} | {int(row.n)} | {row.accuracy:.3f} | {row.mean_confidence:.3f} | {row.gap:.3f} |"
        for row in reliability.itertuples()
    ) + f"""

## 6. 结论

- {display_name} 在测试集上的主要错误集中在 **{worst.label}**，错误率 {worst.error_rate:.2%}；表现最好的是 **{best.label}**。
- 最需要关注的混淆方向是 **{top_pair_label}**，建议结合误判样例做规则或数据增强。
- 领域差异：{domain_note}。
- 长度差异：{longest['length_bin']} 词区间的错误率最高（{longest['error_rate']:.2%}），但需结合样本量判断。
- 置信度：错误样本平均置信度 {error_conf.mean():.3f}，仍有 {high_conf_errors} 条高置信度误判，说明置信度不能单独作为人工复核门槛；ECE={ece:.3f}。

## 7. 输出文件

- `misclassified_{args.name}.csv`：全部误判明细（按置信度降序）
- `per_class_errors_{args.name}.csv` / `domain_errors_{args.name}.csv`
- `top_confusions_{args.name}.csv` / `length_errors_{args.name}.csv` / `reliability_{args.name}.csv`
- `report/figures/error_analysis_{args.name}_*.png`：混淆矩阵、Top 混淆、长度、置信度、可靠性图
"""
    report_path = args.out_dir / f"error_analysis_{args.name}.md"
    report_path.write_text(report, encoding="utf-8")

    summary = {
        "model": args.name,
        "n": n,
        "errors": errors,
        "error_rate": errors / n,
        "accuracy": accuracy,
        "worst_class": worst.label,
        "worst_class_error_rate": float(worst.error_rate),
        "top_confusion": f"{top_pair['true_label']}->{top_pair['pred_label']}" if top_pair is not None else None,
        "ece": ece,
        "high_confidence_errors": high_conf_errors,
    }
    (args.out_dir / f"summary_{args.name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"误差分析完成：{errors}/{n} 错误（{errors / n:.2%}），ECE={ece:.3f}")
    print(f"报告：{report_path}")
    print(f"图表：{args.fig_dir}/error_analysis_{args.name}_*.png")


if __name__ == "__main__":
    main()
