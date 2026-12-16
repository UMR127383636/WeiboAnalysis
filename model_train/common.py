"""文本情感分类共用工具：标签、词表、数据、TextCNN 模型、评估指标与绘图设置。"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "clean"
DICT_DIR = PROJECT_ROOT / "data" / "dict"
FIG_DIR = PROJECT_ROOT / "report" / "figures"
MODEL_DIR = PROJECT_ROOT / "model_train"
RESULTS_DIR = MODEL_DIR / "results"

LABELS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
NUM_CLASSES = len(LABELS)

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1
MAX_LEN = 96
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return f"cpu ({torch.get_num_threads()} threads)"


def load_split(name: str, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / f"smp_{name}.csv"
    return pd.read_csv(path, encoding="utf-8-sig")


def load_stopwords(text_col: str = "tokens_filtered") -> set[str]:
    filename = "stopwords_textcnn_d.txt" if text_col == "tokens_textcnn_d" else "stopwords.txt"
    path = DICT_DIR / filename
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def jieba_tokenize(text: str, stopwords: set[str] | None = None) -> list[str]:
    import jieba

    tokens = [token.strip() for token in jieba.lcut(str(text)) if token.strip()]
    if stopwords:
        tokens = [token for token in tokens if token not in stopwords]
    return tokens


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = list(itos)
        self.stoi = {word: index for index, word in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists, min_freq: int = 2, max_size: int = 50000) -> "Vocab":
        counter = Counter(token for tokens in token_lists for token in tokens)
        words = sorted(
            ((word, freq) for word, freq in counter.items() if freq >= min_freq),
            key=lambda item: (-item[1], item[0]),
        )
        words = [word for word, _ in words][: max_size - 2]
        return cls([PAD, UNK] + words)

    def encode(self, tokens: list[str], max_len: int = MAX_LEN) -> list[int]:
        ids = [self.stoi.get(token, UNK_ID) for token in tokens[:max_len]]
        ids.extend([PAD_ID] * (max_len - len(ids)))
        return ids

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Vocab":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["itos"])


class TextCNNDataset(Dataset):
    def __init__(self, df: pd.DataFrame, text_col: str, vocab: Vocab, max_len: int = MAX_LEN):
        self.input_ids = [
            vocab.encode(str(text).split(), max_len) for text in df[text_col].fillna("").tolist()
        ]
        self.labels = [LABEL2ID[label] for label in df["label"]] if "label" in df.columns else None

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int):
        input_ids = torch.tensor(self.input_ids[index], dtype=torch.long)
        if self.labels is None:
            return input_ids
        return input_ids, torch.tensor(self.labels[index], dtype=torch.long)


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_classes: int = NUM_CLASSES,
        filter_sizes=(2, 3, 4),
        num_filters: int = 100,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(
            nn.Conv2d(1, num_filters, (size, embed_dim)) for size in filter_sizes
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids).unsqueeze(1)
        features = [torch.relu(conv(embedded)).squeeze(3) for conv in self.convs]
        features = [torch.max(feature, dim=2).values for feature in features]
        hidden = self.dropout(torch.cat(features, dim=1))
        return self.fc(hidden)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    labels = list(labels or LABELS)
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label in index and pred_label in index:
            matrix[index[true_label], index[pred_label]] += 1

    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    per_class = {}
    precisions, recalls, f1s = [], [], []
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum() - tp)
        fn = int(matrix[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "n": total,
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt
