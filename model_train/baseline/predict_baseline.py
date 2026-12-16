"""TextCNN 预测脚本：加载最佳权重，对测试集或任意微博文本批量预测。

用法（在项目根目录运行）：
    python model_train/baseline/predict_baseline.py
    python model_train/baseline/predict_baseline.py --csv data/clean/smp_test.csv --out model_train/pred_textcnn_test.csv
    python model_train/baseline/predict_baseline.py --text "今天考试通过了，太开心了"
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
    ID2LABEL,
    LABELS,
    MAX_LEN,
    RESULTS_DIR,
    TextCNN,
    Vocab,
    device_name,
    get_device,
    jieba_tokenize,
    load_stopwords,
    setup_console,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TextCNN 批量预测")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "model_train" / "baseline_textcnn_d" / "s42" / "save_model" / "baseline_best.pth",
    )
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / "data" / "clean" / "smp_test.csv")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "model_train" / "results_textcnn_d_retrain" / "pred_textcnn_d_s42_test.csv")
    parser.add_argument("--text", type=str, default=None, help="只预测一条文本，不读 CSV")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="仅预测前 N 条，便于快速验证")
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    vocab = Vocab(checkpoint["vocab_itos"])
    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=config["embed_dim"],
        num_classes=len(LABELS),
        filter_sizes=tuple(config["filter_sizes"]),
        num_filters=config["num_filters"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, config


@torch.no_grad()
def predict_token_lists(model, token_lists, vocab: Vocab, max_len: int, batch_size: int, device: torch.device):
    all_ids = [vocab.encode(tokens, max_len) for tokens in token_lists]
    probabilities = []
    for start in range(0, len(all_ids), batch_size):
        batch = torch.tensor(all_ids[start : start + batch_size], dtype=torch.long, device=device)
        probabilities.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.vstack(probabilities) if probabilities else np.zeros((0, len(LABELS)))


def token_lists_from_frame(df: pd.DataFrame, text_col: str, stopwords: set[str]) -> list[list[str]]:
    if text_col in df.columns:
        return [str(text).split() for text in df[text_col].fillna("")]
    # 新数据模型只认 tokens_textcnn_d；旧表没有该列时不要误用旧语义的 tokens_filtered，
    # 直接按同一份 D 停用词表从正文重新分词。
    if text_col == "tokens_textcnn_d":
        source_col = "content" if "content" in df.columns else "content_raw"
        return [jieba_tokenize(text, stopwords) for text in df[source_col].fillna("")]
    for fallback in ("tokens_filtered", "tokens"):
        if fallback in df.columns:
            return [str(text).split() for text in df[fallback].fillna("")]
    source_col = "content" if "content" in df.columns else "content_raw"
    return [jieba_tokenize(text, stopwords) for text in df[source_col].fillna("")]


def main() -> None:
    setup_console()
    args = parse_args()
    device = get_device()
    model, vocab, config = load_model(args.checkpoint, device)
    max_len = int(config.get("max_len", MAX_LEN))
    stopwords = load_stopwords(config["text_col"])

    if args.text:
        tokens = jieba_tokenize(args.text, stopwords if config["text_col"] != "tokens" else None)
        probs = predict_token_lists(model, [tokens], vocab, max_len, 1, device)[0]
        best = int(probs.argmax())
        print(json.dumps(
            {
                "text": args.text,
                "label": ID2LABEL[best],
                "confidence": round(float(probs[best]), 4),
                "probabilities": {label: round(float(p), 4) for label, p in zip(LABELS, probs)},
            },
            ensure_ascii=False,
            indent=2,
        ))
        return

    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    if args.limit:
        df = df.head(args.limit).copy()
    token_lists = token_lists_from_frame(df, config["text_col"], stopwords)

    started = time.perf_counter()
    probs = predict_token_lists(model, token_lists, vocab, max_len, args.batch_size, device)
    infer_seconds = time.perf_counter() - started
    pred_ids = probs.argmax(axis=1)

    text_col = "content" if "content" in df.columns else "content_raw"
    output = pd.DataFrame({"text": df[text_col].fillna("").astype(str)})
    if "domain" in df.columns:
        output["domain"] = df["domain"].values
    if "label" in df.columns:
        output["true_label"] = df["label"].values
    output["pred_label"] = [ID2LABEL[i] for i in pred_ids]
    output["confidence"] = probs.max(axis=1).round(4)
    for index, label in enumerate(LABELS):
        output[f"prob_{label}"] = probs[:, index].round(4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, encoding="utf-8-sig")

    meta = {
        "model": "textcnn",
        "checkpoint": str(args.checkpoint),
        "source_csv": str(args.csv),
        "n_samples": int(len(output)),
        "batch_size": args.batch_size,
        "device": device_name(device),
        "infer_time_sec": round(infer_seconds, 4),
        "ms_per_sample": round(infer_seconds * 1000 / max(len(output), 1), 4),
        "throughput_per_sec": round(len(output) / infer_seconds, 2) if infer_seconds else None,
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"预测完成：{len(output)} 条 -> {args.out}")
    print(f"推理耗时 {infer_seconds:.2f}s（{meta['ms_per_sample']:.3f} ms/条，{meta['throughput_per_sec']:.1f} 条/秒）")
    print(f"效率记录 -> {meta_path}")


if __name__ == "__main__":
    main()
