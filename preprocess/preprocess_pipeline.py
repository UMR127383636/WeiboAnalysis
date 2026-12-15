"""从包内 data/source 读取发布文件并生成清洗表。运行依赖见根目录 requirements.txt。"""
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import xlrd
import argparse
import shutil
import subprocess
import sys
from data_split import export_splits
from prepare_ewect import tokenize


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data/source"
CLEAN = PROJECT / "data/clean"
STATS = PROJECT / "data/stats"
RAW = PROJECT / "data/raw"
LABELS = {"angry", "fear", "happy", "neutral", "sad", "surprise"}
SPLITS = [
    ("train", "train", "train"),
    ("val", "eval（刷榜数据集）", "eval_labeled"),
    ("test", "test（最终评测集）/真实评测集", "test_labeled"),
]


def write_csv(path, fields, rows):
    # 写完临时文件后替换目标，以免下游读到半张表。
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_smp():
    rows = []
    for split, folder, suffix in SPLITS:
        for domain in ("usual", "virus"):
            base = SOURCE / "评测数据集/评测数据集" / folder / f"{domain}_{suffix}"
            # 完整 TXT 是 JSON；部分疫情划分仅有可用的旧式 Excel 表。
            if base.with_suffix(".txt").exists():
                records = json.loads(base.with_suffix(".txt").read_text(encoding="utf-8-sig"))
            else:
                sheet = xlrd.open_workbook(str(base.with_suffix(".xlsx"))).sheet_by_index(0)
                records = []
                for index in range(1, sheet.nrows):
                    i, t, label = sheet.row_values(index)
                    records.append(dict(id=int(i), content=t, label=label))
            for item in records:
                if item["label"] not in LABELS:
                    raise ValueError(f"未知标签 {base} {item['id']}")
                raw = item["content"]
                rows.append(dict(split=split, domain=domain, id=item["id"], content_raw=raw,
                                 content=" ".join(raw.split()), label=item["label"]))
    return rows


def clean_smp(report, stopwords):
    rows = read_smp()
    # 格式转换保留原文与官方划分，便于核对清洗前后的样本数。
    raw_rows = (dict(split=r["split"], domain=r["domain"], id=r["id"],
                     content=r["content_raw"], label=r["label"]) for r in rows)
    write_csv(RAW / "SMP2020-EWECT.csv", ["split","domain","id","content","label"], raw_rows)
    texts = defaultdict(set)
    train_labels = defaultdict(set)
    for row in rows:
        texts[row["split"]].add(row["content"])
        if row["split"] == "train" and row["content"]:
            train_labels[row["content"]].add(row["label"])
    conflicts = {t for t, labels in train_labels.items() if len(labels) > 1}
    seen = set()
    kept, dropped = [], []
    for row in rows:
        t, split = row["content"], row["split"]
        # 按测试、验证、训练的优先级保留正文，每条移除记录只归入一种原因。
        reason = ""
        if not t:
            reason = "空正文"
        elif split != "test" and t in texts["test"]:
            reason = "与测试集重合"
        elif split == "train" and t in texts["val"]:
            reason = "与验证集重合"
        elif split == "train" and t in conflicts:
            reason = "训练标签冲突"
        elif split == "train" and t in seen:
            reason = "训练同文同标签"
        if reason:
            dropped.append(dict(**row, reason=reason))
        else:
            kept.append(row)
            if split == "train":
                seen.add(t)

    fields = list(rows[0])
    write_csv(STATS / "smp_removed.csv", fields + ["reason"], dropped)
    for row in kept:
        row["tokens"], row["tokens_filtered"] = tokenize(row["content"], stopwords)
    write_csv(CLEAN / "smp_clean_all.csv", list(kept[0]), kept)
    export_splits(kept, CLEAN)
    report.extend(["", f"训练集内共有 {len(conflicts)} 种非空正文对应多个标签（含跨集重合项）。",
                   "", "|划分|原始|保留|移除原因（每行只计一次）|", "|---|---:|---:|---|"])
    for split, _, _ in SPLITS:
        subset = [r for r in kept if r["split"] == split]
        reasons = Counter(r["reason"] for r in dropped if r["split"] == split)
        detail = "，".join(f"{k} {v}" for k, v in reasons.items()) or "无"
        report.append(f"|{split}|{len(subset)+reasons.total()}|{len(subset)}|{detail}|")


def clean_cov(report, stopwords):
    seen, kept = set(), []
    reasons = Counter()
    shutil.copyfile(SOURCE / "cov_weibo_sample_12000.csv", RAW / "Weibo-COV.csv")
    with (RAW / "Weibo-COV.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames + ["content_raw", "tokens", "tokens_filtered"]
        for row in reader:
            row["content_raw"] = row["content"]
            row["content"] = " ".join(row["content"].split())
            try:
                row["created_at"] = datetime.fromisoformat(row["created_at"]).isoformat(sep=" ")
            except ValueError:
                reasons["无效发布时间"] += 1
                continue
            if not row["content"] or not row["_id"].strip():
                reasons["缺正文或ID"] += 1
                continue
            # 不同 ID 的同文可能是独立传播行为，按微博 ID 去重。
            if row["_id"] in seen:
                reasons["重复微博ID"] += 1
                continue
            seen.add(row["_id"])
            row["tokens"], row["tokens_filtered"] = tokenize(row["content"], stopwords)
            kept.append(row)
    write_csv(CLEAN / "weibocov_clean_time.csv", fields, kept)
    report.extend(["", "## 舆情组交接", "",
                   f"本次输入为data/source/cov_weibo_sample_12000.csv，共 {len(kept)+reasons.total()} 条，保留 {len(kept)} 条。移除原因：{dict(reasons) or '无'}。",
                   "读取 weibocov_clean_time.csv，用 content 推理，用 _id 关联结果，用 created_at 聚合。不同 ID 即使同文也保留，以便统计发文量。月配额按天数比例分配，月内对字段数为 10 的有效记录使用蓄水池随机抽样（种子 42）。"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ltp-model", help="同时生成句法示例；传入 LTP/tiny 或本地模型目录")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    STATS.mkdir(parents=True, exist_ok=True)
    report = ["# 清洗交接记录", "", "## 模型组交接", "",
              "训练、选模、最终评测分别读取 smp_train.csv、smp_val.csv、smp_test.csv。smp_clean_all.csv 仅供汇总。",
              "content_raw 保留原文，content 去除首尾空白并把连续空白合并为空格，保留表情、标点、话题和否定词。label 为六类原标签，split、domain、id 合起来标识来源。",
              "匹配采用清洗后正文完全相等。优先保留官方测试集，然后保留验证集。评测集内部保留原始频次。训练集冲突文本全部隔离，同文同标签只取首次。逐行去向见 smp_removed.csv。"]
    stopwords = set((PROJECT / "data/dict/stopwords.txt").read_text(encoding="utf-8").splitlines())
    clean_smp(report, stopwords)
    clean_cov(report, stopwords)
    if args.ltp_model:
        subprocess.run([sys.executable, str(PROJECT / "preprocess/ltp_syntax_analysis.py"),
                        "--model", args.ltp_model], check=True)
    report.extend(["", "## 复现", "", "安装 requirements.txt 中的预处理依赖后，在交接包根目录运行 python preprocess/preprocess_pipeline.py。"])
    (STATS / "cleaning_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
