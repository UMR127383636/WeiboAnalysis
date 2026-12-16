"""评估对齐新数据（tokens_textcnn_d）重训的 TextCNN，并输出与 BERT R-Drop / D 组对齐的文件。

使用：
    python model_train/eval_textcnn_d.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_train.common import (  # noqa: E402
    ID2LABEL,
    LABELS,
    TextCNN,
    Vocab,
    compute_metrics,
    setup_console,
)

SEEDS = [17, 42, 73]
NEW_DATA = PROJECT_ROOT.parent / "新数据" / "最新过滤"
BASE_DIR = PROJECT_ROOT / "model_train" / "baseline_textcnn_d"
OUT_DIR = PROJECT_ROOT / "model_train" / "results_textcnn_d"
SCOPES = ["overall", "usual", "virus"]


def load_model(checkpoint: Path):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    vocab = Vocab(payload["vocab_itos"])
    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=config["embed_dim"],
        num_classes=len(LABELS),
        filter_sizes=tuple(config["filter_sizes"]),
        num_filters=config["num_filters"],
        dropout=config["dropout"],
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, vocab, config


@torch.no_grad()
def predict_frame(model, vocab: Vocab, config: dict, df: pd.DataFrame, batch_size: int = 256):
    max_len = int(config["max_len"])
    ids = [vocab.encode(str(t).split(), max_len) for t in df[config["text_col"]].fillna("")]
    started = time.perf_counter()
    probs = []
    for start in range(0, len(ids), batch_size):
        batch = torch.tensor(ids[start : start + batch_size], dtype=torch.long)
        probs.append(torch.softmax(model(batch), dim=1).numpy())
    elapsed = time.perf_counter() - started
    return np.vstack(probs) if probs else np.zeros((0, len(LABELS))), elapsed


def scoped_metrics(df: pd.DataFrame, pred_ids: list[int]):
    frame = df.copy()
    frame["pred_label"] = [ID2LABEL[i] for i in pred_ids]
    result = {}
    for scope in SCOPES:
        subset = frame if scope == "overall" else frame[frame["domain"] == scope]
        result[scope] = compute_metrics(subset["label"].tolist(), subset["pred_label"].tolist())
    return result


def build_pred_frame(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    pred_ids = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "id": df["id"].values,
            "domain": df["domain"].values,
            "content": df["content"].fillna("").astype(str).values,
            "true_label": df["label"].values,
            "pred_label": [ID2LABEL[i] for i in pred_ids],
            "confidence": probs.max(axis=1),
        }
    )
    for index, label in enumerate(LABELS):
        out[f"prob_{label}"] = probs[:, index]
    return out


def main() -> None:
    setup_console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(NEW_DATA / "smp_test.csv", encoding="utf-8-sig")
    val_df = pd.read_csv(NEW_DATA / "smp_val.csv", encoding="utf-8-sig")

    metric_rows, class_rows, confusion_rows = [], [], []
    val_summary: dict[str, dict[str, float]] = {}
    test_summary: dict[str, dict[str, float]] = {}

    for seed in SEEDS:
        checkpoint = BASE_DIR / f"s{seed}" / "save_model" / "baseline_best.pth"
        if not checkpoint.exists():
            print(f"跳过 seed {seed}：缺少 {checkpoint}")
            continue
        model, vocab, config = load_model(checkpoint)
        test_probs, test_seconds = predict_frame(model, vocab, config, test_df)
        val_probs, _ = predict_frame(model, vocab, config, val_df)

        test_pred = build_pred_frame(test_df, test_probs)
        pred_path = OUT_DIR / f"pred_textcnn_d_s{seed}_test.csv"
        test_pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

        tm = scoped_metrics(test_df, test_probs.argmax(axis=1).tolist())
        vm = scoped_metrics(val_df, val_probs.argmax(axis=1).tolist())
        val_summary[str(seed)] = {s: vm[s]["macro_f1"] for s in SCOPES}
        test_summary[str(seed)] = {s: tm[s]["macro_f1"] for s in SCOPES}

        for scope in SCOPES:
            m = tm[scope]
            metric_rows.append(
                {
                    "seed": seed,
                    "scope": scope,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "macro_precision": m["macro_precision"],
                    "macro_recall": m["macro_recall"],
                    "macro_f1": m["macro_f1"],
                }
            )
            for label in LABELS:
                pc = m["per_class"][label]
                class_rows.append(
                    {
                        "seed": seed,
                        "scope": scope,
                        "label": label,
                        "precision": pc["precision"],
                        "recall": pc["recall"],
                        "f1": pc["f1"],
                        "support": pc["support"],
                    }
                )
            conf = m["confusion_matrix"]
            for actual_index, actual in enumerate(LABELS):
                row = {"seed": seed, "scope": scope, "actual": actual}
                for predicted_index, predicted in enumerate(LABELS):
                    row[predicted] = conf[actual_index][predicted_index]
                confusion_rows.append(row)

        weights_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        detailed = {
            "model": f"textcnn_d_s{seed}",
            "weights_sha256": weights_sha,
            "prediction_csv": str(pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "test_metrics": {
                scope: {k: v for k, v in tm[scope].items() if k != "confusion_matrix"} for scope in SCOPES
            },
            "confusion_matrix": np.asarray(tm["overall"]["confusion_matrix"]).tolist(),
            "mean_domain_macro_f1": (tm["usual"]["macro_f1"] + tm["virus"]["macro_f1"]) / 2,
            "test_end_to_end_seconds": round(test_seconds, 4),
        }
        (OUT_DIR / f"eval_textcnn_d_s{seed}.json").write_text(
            json.dumps(detailed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"seed {seed}: test Acc={tm['overall']['accuracy']:.4f} "
            f"MacroF1={tm['overall']['macro_f1']:.4f} "
            f"(usual {tm['usual']['macro_f1']:.4f}, virus {tm['virus']['macro_f1']:.4f})"
        )

    pd.DataFrame(metric_rows).to_csv(OUT_DIR / "textcnn_d_测试指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(class_rows).to_csv(OUT_DIR / "textcnn_d_测试分类别.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(OUT_DIR / "textcnn_d_测试混淆矩阵.csv", index=False, encoding="utf-8-sig")

    def write_summary(summary: dict[str, dict[str, float]], filename: str) -> None:
        rows = []
        for scope in SCOPES:
            values = [summary[str(seed)][scope] for seed in SEEDS if str(seed) in summary]
            if not values:
                continue
            row = {"组": "textcnn_d", "范围": scope}
            for seed in SEEDS:
                if str(seed) in summary:
                    row[str(seed)] = summary[str(seed)][scope]
            row["均值"] = float(np.mean(values))
            row["标准差"] = float(np.std(values, ddof=0))
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")

    write_summary(val_summary, "textcnn_d_三种子汇总_val.csv")
    write_summary(test_summary, "textcnn_d_三种子汇总_test.csv")
    print(f"输出目录：{OUT_DIR}")


if __name__ == "__main__":
    main()
