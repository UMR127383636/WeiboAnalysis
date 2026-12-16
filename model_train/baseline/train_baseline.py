"""TextCNN 基线模型训练：构建词表、训练、按疫情验证集 Macro-F1 选最佳权重，并支持小型超参搜索。

用法（在项目根目录 weibo_opinion_mining/ 下运行）：
    python model_train/baseline/train_baseline.py --tune      # 超参搜索
    python model_train/baseline/train_baseline.py --from-tuning  # 用搜索结果正式训练
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model_train.common import (  # noqa: E402
    ID2LABEL,
    LABELS,
    MAX_LEN,
    NUM_CLASSES,
    SEED,
    TextCNN,
    TextCNNDataset,
    Vocab,
    compute_metrics,
    count_parameters,
    device_name,
    get_device,
    load_split,
    set_seed,
    setup_console,
)

LOGGER = logging.getLogger("textcnn")

BASE_CONFIG = {
    "text_col": "tokens_textcnn_d",
    "max_len": MAX_LEN,
    "min_freq": 2,
    "max_vocab": 50000,
    "embed_dim": 128,
    "filter_sizes": [2, 3, 4],
    "num_filters": 100,
    "dropout": 0.5,
    "lr": 2e-3,
    "batch_size": 64,
    "class_weight": False,
    "label_smoothing": 0.1,
    "weight_decay": 0.0001,
}

SEARCH_GRID = [
    {},
    {"lr": 5e-4},
    {"lr": 1e-3},
    {"filter_sizes": [3, 4, 5]},
    {"embed_dim": 256, "num_filters": 128},
    {"class_weight": True},
    {"text_col": "tokens"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 TextCNN 情感分类基线")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "clean")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tune", action="store_true", help="运行小型超参搜索")
    parser.add_argument("--grid-id", type=int, default=None, choices=range(1, len(SEARCH_GRID) + 1), help="只运行第 N 组配置")
    parser.add_argument("--from-tuning", action="store_true", help="读取 tuning_results.csv 的最优配置训练")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--search-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--num-filters", type=int, default=None)
    parser.add_argument("--filter-sizes", type=str, default=None, help="例如 2,3,4")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--text-col", type=str, default=None, choices=["tokens", "tokens_filtered", "tokens_textcnn_d"])
    parser.add_argument("--class-weight", action="store_true", help="使用类别频次倒数加权交叉熵")
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = PROJECT_ROOT / "model_train" / "baseline_textcnn_d_retrain" / f"s{args.seed}"
    return args


def setup_logging(log_path: Path, mode: str = "w") -> None:
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)


def build_vocab(train_df: pd.DataFrame, config: dict) -> Vocab:
    token_lists = [str(text).split() for text in train_df[config["text_col"]].fillna("")]
    vocab = Vocab.build(token_lists, min_freq=config["min_freq"], max_size=config["max_vocab"])
    LOGGER.info("词表规模：%d（min_freq=%d，最大 %d）", len(vocab), config["min_freq"], config["max_vocab"])
    return vocab


def make_class_weights(train_df: pd.DataFrame, device: torch.device) -> torch.Tensor | None:
    counts = train_df["label"].value_counts()
    total = len(train_df)
    weights = []
    for label in LABELS:
        count = int(counts.get(label, 0))
        weights.append(total / (NUM_CLASSES * count) if count else 0.0)
    LOGGER.info("类别权重：%s", {label: round(w, 3) for label, w in zip(LABELS, weights)})
    return torch.tensor(weights, dtype=torch.float, device=device)


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for input_ids, targets in loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(model, loader, device) -> tuple[list[str], list[str], float]:
    model.eval()
    y_true, y_pred = [], []
    total_loss, total = 0.0, 0
    for input_ids, targets in loader:
        input_ids, targets = input_ids.to(device), targets.to(device)
        logits = model(input_ids)
        total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        total += targets.size(0)
        y_true.extend(ID2LABEL[i] for i in targets.cpu().tolist())
        y_pred.extend(ID2LABEL[i] for i in logits.argmax(dim=1).cpu().tolist())
    return y_true, y_pred, total_loss / total


def summarize(metrics: dict) -> dict:
    return {
        "n": metrics["n"],
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
    }


def train_config(
    config: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    vocab: Vocab,
    device: torch.device,
    epochs: int,
    patience: int,
    seed: int,
) -> dict:
    set_seed(seed)
    train_dataset = TextCNNDataset(train_df, config["text_col"], vocab, config["max_len"])
    val_dataset = TextCNNDataset(val_df, config["text_col"], vocab, config["max_len"])
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=train_generator,
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0)
    val_domains = val_df["domain"].tolist()

    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=config["embed_dim"],
        num_classes=NUM_CLASSES,
        filter_sizes=tuple(config["filter_sizes"]),
        num_filters=config["num_filters"],
        dropout=config["dropout"],
    ).to(device)
    weight = make_class_weights(train_df, device) if config["class_weight"] else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=config.get("label_smoothing", 0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0))

    history = []
    best = {"monitor": -1.0, "epoch": 0, "state": None, "val_overall": None, "val_virus": None}
    patience_left = patience
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        y_true, y_pred, val_loss = evaluate_loader(model, val_loader, device)
        overall = compute_metrics(y_true, y_pred)
        virus_mask = [domain == "virus" for domain in val_domains]
        virus = compute_metrics(
            [t for t, keep in zip(y_true, virus_mask) if keep],
            [p for p, keep in zip(y_pred, virus_mask) if keep],
        )
        monitor = virus["macro_f1"] if virus["n"] else overall["macro_f1"]
        elapsed = time.perf_counter() - epoch_started

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(overall["accuracy"], 4),
                "val_macro_f1": round(overall["macro_f1"], 4),
                "val_virus_macro_f1": round(virus["macro_f1"], 4),
                "epoch_seconds": round(elapsed, 1),
            }
        )
        LOGGER.info(
            "epoch %02d | train_loss %.4f acc %.4f | val_loss %.4f acc %.4f macroF1 %.4f | virus val macroF1 %.4f | %.1fs",
            epoch,
            train_loss,
            train_acc,
            val_loss,
            overall["accuracy"],
            overall["macro_f1"],
            virus["macro_f1"],
            elapsed,
        )

        if monitor > best["monitor"] + 1e-6:
            best = {
                "monitor": monitor,
                "epoch": epoch,
                "state": deepcopy(model.state_dict()),
                "val_overall": summarize(overall),
                "val_virus": summarize(virus),
            }
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                LOGGER.info("验证集指标连续 %d 轮未提升，提前停止。", patience)
                break

    total_time = time.perf_counter() - started
    model.load_state_dict(best["state"])
    return {
        "model": model,
        "config": config,
        "history": history,
        "best_epoch": best["epoch"],
        "val_overall": best["val_overall"],
        "val_virus": best["val_virus"],
        "train_time_sec": round(total_time, 1),
        "params": count_parameters(model),
        "epochs_trained": len(history),
    }


def run_tuning(args, train_df, val_df, device, out_dir: Path) -> pd.DataFrame:
    rows = []
    grid = list(enumerate(SEARCH_GRID, start=1))
    if args.grid_id:
        grid = [(args.grid_id, SEARCH_GRID[args.grid_id - 1])]
    for index, overrides in grid:
        config = deepcopy(BASE_CONFIG)
        config.update(overrides)
        config["batch_size"] = args.batch_size or BASE_CONFIG["batch_size"]
        LOGGER.info("=== 搜索 %d/%d：%s", index, len(SEARCH_GRID), config)
        vocab = build_vocab(train_df, config)
        result = train_config(
            config,
            train_df,
            val_df,
            vocab,
            device,
            epochs=args.search_epochs,
            patience=2,
            seed=args.seed,
        )
        rows.append(
            {
                "config_id": index,
                "text_col": config["text_col"],
                "lr": config["lr"],
                "embed_dim": config["embed_dim"],
                "filter_sizes": "|".join(map(str, config["filter_sizes"])),
                "num_filters": config["num_filters"],
                "dropout": config["dropout"],
                "class_weight": config["class_weight"],
                "tokens_filtered": config["text_col"] == "tokens_filtered",
                "best_epoch": result["best_epoch"],
                "epochs_trained": result["epochs_trained"],
                "val_acc": result["val_overall"]["accuracy"],
                "val_macro_f1": result["val_overall"]["macro_f1"],
                "val_virus_macro_f1": result["val_virus"]["macro_f1"],
                "train_time_sec": result["train_time_sec"],
                "config_json": json.dumps(config, ensure_ascii=False),
            }
        )

    table = pd.DataFrame(rows)
    result_path = out_dir / "tuning_results.csv"
    if result_path.exists():
        previous = pd.read_csv(result_path)
        table = pd.concat([previous[~previous["config_id"].isin(table["config_id"])], table], ignore_index=True)
    table = table.sort_values("val_virus_macro_f1", ascending=False)
    table.to_csv(result_path, index=False, encoding="utf-8-sig")
    LOGGER.info("超参搜索结果（按疫情验证集 Macro-F1 排序）：\n%s", table.drop(columns=["config_json"]).to_string(index=False))
    LOGGER.info("结果已写入 %s", result_path)
    return table


def load_best_config(out_dir: Path) -> dict:
    path = out_dir / "tuning_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到 {path}，请先运行 --tune")
    table = pd.read_csv(path)
    best_row = table.sort_values("val_virus_macro_f1", ascending=False).iloc[0]
    return json.loads(best_row["config_json"])


def save_training_outputs(result: dict, vocab: Vocab, out_dir: Path, device: torch.device, seed: int) -> None:
    model_dir = out_dir / "save_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = result["config"]
    torch.save(
        {
            "model_state_dict": result["model"].state_dict(),
            "config": config,
            "vocab_itos": vocab.itos,
            "labels": LABELS,
            "max_len": config["max_len"],
            "val_overall": result["val_overall"],
            "val_virus": result["val_virus"],
        },
        model_dir / "baseline_best.pth",
    )
    vocab.save(model_dir / "vocab.json")
    (model_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    history = result["history"]
    (out_dir / "baseline_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = {
        "model": "textcnn",
        "device": device_name(device),
        "seed": seed,
        "config": config,
        "vocab_size": len(vocab),
        "params": result["params"],
        "train_time_sec": result["train_time_sec"],
        "epochs_trained": result["epochs_trained"],
        "best_epoch": result["best_epoch"],
        "search_monitor": "virus_val_macro_f1",
        "val_overall": result["val_overall"],
        "val_virus": result["val_virus"],
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("最佳权重已保存：%s", model_dir / "baseline_best.pth")
    LOGGER.info("训练指标已保存：%s", out_dir / "baseline_metrics.json")


def build_final_config(args) -> dict:
    config = deepcopy(BASE_CONFIG)
    if args.from_tuning:
        config.update(load_best_config(args.out_dir))
    if args.text_col:
        config["text_col"] = args.text_col
    if args.lr is not None:
        config["lr"] = args.lr
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.embed_dim is not None:
        config["embed_dim"] = args.embed_dim
    if args.num_filters is not None:
        config["num_filters"] = args.num_filters
    if args.dropout is not None:
        config["dropout"] = args.dropout
    if args.filter_sizes:
        config["filter_sizes"] = [int(size) for size in args.filter_sizes.split(",")]
    if args.class_weight:
        config["class_weight"] = True
    if args.label_smoothing is not None:
        config["label_smoothing"] = args.label_smoothing
    if args.weight_decay is not None:
        config["weight_decay"] = args.weight_decay
    return config


def main() -> None:
    setup_console()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_name = "tuning_log.txt" if args.tune else "baseline_log.txt"
    setup_logging(args.out_dir / log_name, mode="a" if args.tune else "w")
    set_seed(args.seed)
    device = get_device()
    LOGGER.info("设备：%s", device_name(device))

    train_df = load_split("train", args.data_dir)
    val_df = load_split("val", args.data_dir)
    LOGGER.info("训练集 %s | 验证集 %s", train_df.shape, val_df.shape)

    if args.tune:
        run_tuning(args, train_df, val_df, device, args.out_dir)
        return

    config = build_final_config(args)
    LOGGER.info("训练配置：%s", config)
    vocab = build_vocab(train_df, config)
    result = train_config(
        config,
        train_df,
        val_df,
        vocab,
        device,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )
    save_training_outputs(result, vocab, args.out_dir, device, args.seed)
    LOGGER.info(
        "训练完成：最佳 epoch=%d，验证集 Macro-F1=%.4f，疫情验证集 Macro-F1=%.4f",
        result["best_epoch"],
        result["val_overall"]["macro_f1"],
        result["val_virus"]["macro_f1"],
    )


if __name__ == "__main__":
    main()
