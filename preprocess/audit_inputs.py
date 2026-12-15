"""第一步：只读原始数据，生成交接用核验记录。依赖 xlrd==2.0.2。"""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import xlrd


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data/source"
SMP = SOURCE / "评测数据集" / "评测数据集"
report = ["# 第一步：原始数据核验", "", "## SMP2020 六分类数据", "",
          "使用自带划分，测试部分选真实评测集。空白和重复均按去除首尾空白后的正文计算。重复数为同一文件内多出的行数。", "",
          "| 场景 | 划分 | 条数 | 空正文 | 重复非空正文 | 标签计数 |",
          "|---|---|---:|---:|---:|---|"]
# 每个划分单独保存非空正文集合，用交集检查跨划分重合。
texts = {}
for split, folder, suffix in [
    ("train", "train", "train"),
    ("val", "eval（刷榜数据集）", "eval_labeled"),
    ("test", "test（最终评测集）/真实评测集", "test_labeled"),
]:
    texts[split] = set()
    for domain in ("usual", "virus"):
        path = SMP / folder / f"{domain}_{suffix}.xlsx"
        if path.with_suffix(".txt").exists():
            rows = json.loads(path.with_suffix(".txt").read_text(encoding="utf-8-sig"))
            content = Counter(row["content"].strip() for row in rows)
            labels = Counter(row["label"] for row in rows)
        else:
            sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
            content = Counter(str(x).strip() for x in sheet.col_values(1, 1))
            labels = Counter(sheet.col_values(2, 1))
        blank = content.pop("", 0)
        duplicates = sum(content.values()) - len(content)
        texts[split].update(content)
        counts = "，".join(f"{k} {v}" for k, v in sorted(labels.items()))
        report.append(f"| {domain} | {split} | {sum(labels.values())} | {blank} | {duplicates} | {counts} |")

report.extend(["", "跨划分完全相同的非空正文数（合并两个场景后按不同文本计数）："])
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    report.append(f"- {a} / {b}：{len(texts[a] & texts[b])}")

# 按发布时间统计日期覆盖，采集时间仅作为原始元数据。
dates = Counter()
invalid = empty = total = 0
with (SOURCE / "cov_weibo_sample_12000.csv").open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        total += 1
        empty += not row["content"].strip()
        try:
            dates[datetime.fromisoformat(row["created_at"]).date()] += 1
        except ValueError:
            invalid += 1

report.extend(["", "## Weibo-COV 本地样本", "",
               f"共 {total} 条，空正文 {empty} 条，无法解析的发布时间 {invalid} 条。",
               f"有效日期从 {min(dates)} 到 {max(dates)}，覆盖 {len(dates)} 个有记录的日期。",
               "此统计仅针对样本。月度原始记录数与占比另见 weibocov_sampling.csv，月配额按天数比例分配，月内对字段数为 10 的有效记录使用蓄水池随机抽样（种子 42）。", "",
               "## 交接说明", "",
               "六分类使用原始英文标签。后续清洗应保留原始正文、来源和划分，并记录每一步删改的条数。"])
output = PROJECT / "data/stats/raw_data_audit.md"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(report) + "\n", encoding="utf-8")
