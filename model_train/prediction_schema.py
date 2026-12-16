"""Shared prediction table contract, independent of model-loading dependencies."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ("angry", "fear", "happy", "neutral", "sad", "surprise")
PREDICTION_COLUMNS = (
    "pred_label", "confidence", "score",
    *(f"prob_{label}" for label in LABELS),
    *(f"p_{label}" for label in LABELS),
)


def attach_predictions(df: pd.DataFrame, results: list[dict], text_col: str = "content") -> pd.DataFrame:
    """Preserve input metadata/IDs and replace both families of prediction fields together.

    The canonical evaluation columns are confidence/prob_*; score/p_* are
    equivalent aliases for the existing timeline and dashboard readers.
    """
    if len(df) != len(results):
        raise ValueError(f"预测行数 {len(results)} 与输入行数 {len(df)} 不一致")
    output = df.copy()
    if not text_col.startswith("tokens") and text_col in output:
        if "content" not in output:
            output["content"] = output[text_col]
        output["text"] = output[text_col]
    elif "content" in output:
        output["text"] = output["content"]
    if "label" in output:
        output["true_label"] = output["label"]

    labels = [row["label"] for row in results]
    if not set(labels).issubset(LABELS):
        raise ValueError("预测包含未知情绪标签")
    output["pred_label"] = labels
    output["confidence"] = [float(row["confidence"]) for row in results]
    output["score"] = output["confidence"]
    for label in LABELS:
        col = f"prob_{label}"
        output[col] = [float(row["probabilities"][label]) for row in results]
        output[f"p_{label}"] = output[col]
    if results:
        matrix = output[[f"prob_{label}" for label in LABELS]].to_numpy(dtype=float)
        confidence = output["confidence"].to_numpy(dtype=float)
        predicted = np.array([LABELS.index(label) for label in labels])
        if (not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any()
                or not np.allclose(matrix.sum(axis=1), 1.0, atol=0.001, rtol=0)
                or not np.allclose(confidence, matrix[np.arange(len(results)), predicted], atol=0.0001, rtol=0)
                or not np.allclose(confidence, matrix.max(axis=1), atol=0.0001, rtol=0)):
            raise ValueError("预测标签、置信度与六类概率不一致")
    return output


def attach_probabilities(df: pd.DataFrame, probabilities: np.ndarray, text_col: str = "content") -> pd.DataFrame:
    """Serialize batched model probabilities under the shared contract."""
    values = np.asarray(probabilities)
    if values.shape != (len(df), len(LABELS)):
        raise ValueError("预测概率数组维度与输入行数或标签数不一致")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("预测概率包含无效值")
    results = []
    for probs in values:
        best = int(probs.argmax())
        results.append({
            "label": LABELS[best],
            "confidence": round(float(probs[best]), 4),
            "probabilities": {label: round(float(p), 4) for label, p in zip(LABELS, probs)},
        })
    return attach_predictions(df, results, text_col=text_col)


def predict_dataframe(df: pd.DataFrame, predictor, text_col: str, batch_size: int,
                      pretokenized_column: str | None = None) -> pd.DataFrame:
    """Route raw texts or the exact token column expected by the checkpoint."""
    if text_col not in df:
        raise ValueError(f"缺少模型输入列：{text_col}")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    texts = df[text_col].fillna("").astype(str).tolist()
    if text_col.startswith("tokens"):
        if text_col != pretokenized_column:
            expected = pretokenized_column or "content（正文）"
            raise ValueError(f"当前模型应使用 {expected}，不可使用 {text_col}")
        results = predictor.predict_tokens([text.split() for text in texts], batch_size=batch_size)
    else:
        results = predictor.predict(texts, batch_size=batch_size)
    return attach_predictions(df, results, text_col=text_col)
