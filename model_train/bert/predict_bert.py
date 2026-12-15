"""BERT 预测与统一接口适配：生成与 TextCNN 同格式的预测结果、指标和效率记录。

用法（在项目根目录运行）：
    python model_train/bert/predict_bert.py
    python model_train/bert/predict_bert.py --limit 200   # 快速联调

作为统一推理接口的后端：
    from model_train.model_infer_api import predict_texts
    predict_texts(texts, model_name="bert")
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model_train.common import (  # noqa: E402
    LABELS,
    RESULTS_DIR,
    compute_metrics,
    device_name,
    get_device,
    load_split,
    setup_console,
)
from model_train.bert.bert_infer import MODEL_DIR, EmotionPredictor  # noqa: E402


class BertPredictor:
    def __init__(self, model_dir: Path | str | None = None, device: torch.device | None = None):
        self.inner = EmotionPredictor(model_dir, device) if model_dir else EmotionPredictor(device=device)

    def predict(self, texts, batch_size: int = 64) -> list[dict]:
        rows = self.inner.predict_batch(texts, batch_size=batch_size)
        return [
            {
                "text": row["text"],
                "label": row["pred_label"],
                "confidence": round(float(row["score"]), 4),
                "probabilities": {label: round(float(row[f"p_{label}"]), 4) for label in LABELS},
            }
            for row in rows
        ]


_PREDICTOR: BertPredictor | None = None


def get_predictor() -> BertPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = BertPredictor()
    return _PREDICTOR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BERT 批量预测与指标记录")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "clean" / "smp_test.csv")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "pred_bert_rdrop10_s42_test.csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    return parser.parse_args()


def forward_probabilities(predictor: EmotionPredictor, texts: list[str], batch_size: int):
    """只计时前向计算（分词与张量准备在计时之前完成），与 TextCNN 的计时口径一致。"""
    batch_size = min(batch_size, 16)
    batches = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = predictor.encode(chunk)
        batches.append(encoded)

    started = time.perf_counter()
    probabilities = []
    with torch.inference_mode():
        for encoded in batches:
            inputs = {key: value.to(predictor.device) for key, value in encoded.items()}
            with torch.autocast(device_type=predictor.device.type, dtype=torch.float16, enabled=predictor.device.type == "cuda"):
                logits = predictor.model(**inputs).logits
            probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
    elapsed = time.perf_counter() - started
    return np.vstack(probabilities), elapsed


def metrics_summary(frame: pd.DataFrame, mask=None) -> dict:
    if mask is not None:
        frame = frame[mask]
    metrics = compute_metrics(frame["true_label"].tolist(), frame["pred_label"].tolist())
    return {key: value for key, value in metrics.items() if key != "confusion_matrix"}


def main() -> None:
    setup_console()
    args = parse_args()
    device = get_device()
    model_dir = Path(args.model_dir or MODEL_DIR)
    model_name = model_dir.name
    predictor = EmotionPredictor(model_dir, device=device)
    model = predictor.model
    params = sum(parameter.numel() for parameter in model.parameters())

    frame = pd.read_csv(args.csv, encoding="utf-8-sig")
    if args.limit:
        frame = frame.head(args.limit).copy()
    texts = frame["content"].fillna("").astype(str).tolist()

    probabilities, infer_seconds = forward_probabilities(predictor, texts, args.batch_size)
    pred_labels = [LABELS[index] for index in probabilities.argmax(axis=1)]

    output = pd.DataFrame({"text": texts})
    if "domain" in frame.columns:
        output["domain"] = frame["domain"].values
    if "label" in frame.columns:
        output["true_label"] = frame["label"].values
    output["pred_label"] = pred_labels
    output["confidence"] = probabilities.max(axis=1).round(4)
    for index, label in enumerate(LABELS):
        output[f"prob_{label}"] = probabilities[:, index].round(4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, encoding="utf-8-sig")

    meta = {
        "model": model_name,
        "source_csv": str(args.csv),
        "n_samples": int(len(output)),
        "batch_size": args.batch_size,
        "device": device_name(device),
        "infer_time_sec": round(infer_seconds, 4),
        "ms_per_sample": round(infer_seconds * 1000 / max(len(output), 1), 4),
        "throughput_per_sec": round(len(output) / infer_seconds, 2) if infer_seconds else None,
        "timing_scope": "forward-only, tokenization excluded (same as TextCNN)",
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if "true_label" in output.columns and not args.limit:
        val_frame = load_split("val")
        val_probabilities, _ = forward_probabilities(
            predictor, val_frame["content"].fillna("").astype(str).tolist(), args.batch_size
        )
        val_predictions = pd.DataFrame(
            {
                "true_label": val_frame["label"].values,
                "pred_label": [LABELS[index] for index in val_probabilities.argmax(axis=1)],
                "domain": val_frame["domain"].values,
            }
        )
        virus = val_predictions["domain"] == "virus"
        metrics = {
            "model": model_name,
            "device": device_name(device),
            "params": int(params),
            "train_time_sec": None,
            "best_epoch": None,
            "epochs_trained": None,
            "note": "验证集指标由本地推理计算；训练记录仅在模型匹配时读取。",
            "config": {
                "model_dir": str(predictor.model.config.name_or_path),
                "hidden_size": model.config.hidden_size,
                "num_hidden_layers": model.config.num_hidden_layers,
                "max_length": predictor.max_length,
            },
            "val_overall": metrics_summary(val_predictions),
            "val_virus": metrics_summary(val_predictions, virus),
        }
        (PROJECT_ROOT / "model_train" / "bert" / f"{model_name}_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"验证集 Macro-F1 {metrics['val_overall']['macro_f1']:.4f}，疫情验证集 Macro-F1 {metrics['val_virus']['macro_f1']:.4f}")

    print(f"预测完成：{len(output)} 条 -> {args.out}")
    print(f"推理耗时 {infer_seconds:.2f}s（{meta['ms_per_sample']:.3f} ms/条，{meta['throughput_per_sec']:.1f} 条/秒）")


if __name__ == "__main__":
    main()
