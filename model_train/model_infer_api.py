"""统一批量推理接口（重点交付）：舆情组直接导入即可把文本批量转成【文本，情感标签，置信度】。

用法：
    from model_train.model_infer_api import batch_predict_dataframe, predict_texts
    results = predict_texts(["今天小区解封了，太开心了", "新增确诊又破万了，好害怕"])
    df = batch_predict_dataframe(weibocov_df, text_col="content")

BERT 后端：成员B 在 model_train/bert/predict_bert.py 中提供 get_predictor()，
返回对象需实现 predict(texts, batch_size=64) -> [{"text", "label", "confidence"}, ...]。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_train.common import (  # noqa: E402
    ID2LABEL,
    LABELS,
    MAX_LEN,
    TextCNN,
    Vocab,
    get_device,
    jieba_tokenize,
    load_stopwords,
    setup_console,
)

TEXTCNN_D_CHECKPOINT = PROJECT_ROOT / "model_train" / "baseline_textcnn_d" / "s42" / "save_model" / "baseline_best.pth"
TEXTCNN_BASELINE_CHECKPOINT = PROJECT_ROOT / "model_train" / "legacy_textcnn" / "baseline" / "save_model" / "baseline_best.pth"
DEFAULT_CHECKPOINT = TEXTCNN_D_CHECKPOINT


class TextCNNPredictor:
    def __init__(self, checkpoint: Path | str = DEFAULT_CHECKPOINT, device: torch.device | None = None):
        self.device = device or get_device()
        payload = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.config = payload["config"]
        self.max_len = int(self.config.get("max_len", MAX_LEN))
        self.vocab = Vocab(payload["vocab_itos"])
        self.model = TextCNN(
            vocab_size=len(self.vocab),
            embed_dim=self.config["embed_dim"],
            num_classes=len(LABELS),
            filter_sizes=tuple(self.config["filter_sizes"]),
            num_filters=self.config["num_filters"],
            dropout=self.config["dropout"],
        ).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        self.stopwords = load_stopwords(self.config["text_col"]) if self.config["text_col"] != "tokens" else set()

    @torch.no_grad()
    def _probabilities(self, token_lists, batch_size: int) -> np.ndarray:
        all_ids = [self.vocab.encode(tokens, self.max_len) for tokens in token_lists]
        all_probabilities = []
        for start in range(0, len(all_ids), batch_size):
            batch = torch.tensor(all_ids[start : start + batch_size], dtype=torch.long, device=self.device)
            all_probabilities.append(torch.softmax(self.model(batch), dim=1).cpu().numpy())
        return np.vstack(all_probabilities) if all_probabilities else np.zeros((0, len(LABELS)))

    def _format(self, texts, probabilities: np.ndarray) -> list[dict]:
        results = []
        for text, probs in zip(texts, probabilities):
            best = int(probs.argmax())
            results.append(
                {
                    "text": text,
                    "label": ID2LABEL[best],
                    "confidence": round(float(probs[best]), 4),
                    "probabilities": {label: round(float(p), 4) for label, p in zip(LABELS, probs)},
                }
            )
        return results

    def predict(self, texts, batch_size: int = 64) -> list[dict]:
        texts = [str(text) for text in texts]
        token_lists = [jieba_tokenize(text, self.stopwords) for text in texts]
        return self._format(texts, self._probabilities(token_lists, batch_size))

    def predict_tokens(self, token_lists, batch_size: int = 64) -> list[dict]:
        texts = [" ".join(map(str, tokens)) for tokens in token_lists]
        return self._format(texts, self._probabilities(token_lists, batch_size))


_PREDICTORS: dict[str, object] = {}


def get_predictor(model_name: str = "bert"):
    if model_name in _PREDICTORS:
        return _PREDICTORS[model_name]
    if model_name in ("textcnn", "textcnn_d"):
        predictor = TextCNNPredictor(TEXTCNN_D_CHECKPOINT)
    elif model_name in ("textcnn_baseline", "textcnn_old"):
        predictor = TextCNNPredictor(TEXTCNN_BASELINE_CHECKPOINT)
    elif model_name == "bert":
        try:
            from model_train.bert.predict_bert import get_predictor as get_bert_predictor
        except Exception as exc:
            raise RuntimeError(
                "BERT 推理后端尚未交付。请确认成员B已提供 model_train/bert/predict_bert.py 与权重。"
            ) from exc
        predictor = get_bert_predictor()
    else:
        raise ValueError(f"未知模型：{model_name}，可选 bert / textcnn / textcnn_baseline")
    _PREDICTORS[model_name] = predictor
    return predictor


def predict_texts(texts, model_name: str = "bert", batch_size: int = 64) -> list[dict]:
    return get_predictor(model_name).predict(texts, batch_size=batch_size)


def batch_predict_dataframe(
    df: pd.DataFrame,
    text_col: str = "content",
    model_name: str = "bert",
    batch_size: int = 64,
) -> pd.DataFrame:
    predictor = get_predictor(model_name)
    if model_name in ("textcnn", "textcnn_d", "textcnn_baseline", "textcnn_old") and text_col.startswith("tokens"):
        token_lists = [str(text).split() for text in df[text_col].fillna("")]
        results = predictor.predict_tokens(token_lists, batch_size)
    else:
        results = predict_texts(df[text_col].fillna("").astype(str).tolist(), model_name, batch_size)
    output = df.copy()
    output["pred_label"] = [result["label"] for result in results]
    output["confidence"] = [result["confidence"] for result in results]
    for label in LABELS:
        output[f"prob_{label}"] = [result["probabilities"][label] for result in results]
    return output


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description="统一推理接口演示")
    parser.add_argument("--text", nargs="+", required=True, help="一条或多条待预测文本")
    parser.add_argument("--model", default="bert", choices=["bert", "textcnn", "textcnn_baseline"])
    args = parser.parse_args()
    for result in predict_texts(args.text, model_name=args.model):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
