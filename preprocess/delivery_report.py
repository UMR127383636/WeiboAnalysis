"""汇总质量统计，生成报告组使用的图件。先运行清洗及两项绘图脚本。"""
import csv
import shutil
from collections import Counter
from pathlib import Path


project = Path(__file__).resolve().parents[1]
data = project / "data"
stats = data / "stats"


def read(relative):
    with (data / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


raw = read("raw/SMP2020-EWECT.csv")
clean = read("clean/smp_clean_all.csv")
dropped = read("stats/smp_removed.csv")
cov = read("raw/Weibo-COV.csv")
cov_kept = read("clean/weibocov_clean_time.csv")
days = read("stats/weibocov_daily_counts.csv")
assert len(raw) == len(clean) + len(dropped)
lines = ["# 数据统计与质量报告", "",
         "|输入|原始条数|交付条数|移除率（占原始）|", "|---|---:|---:|---:|"]
for name, before, after in [("EWECT", len(raw), len(clean)), ("Weibo-COV 按月样本", len(cov), len(cov_kept))]:
    lines.append(f"|{name}|{before:,}|{after:,}|{(before-after)/before:.2%}|")
blank = sum(not r["content"].strip() for r in raw)
lines.extend(["", f"EWECT 原始空正文 {blank} 条，占 {blank/len(raw):.4%}。下表按清洗优先级统计，每条移除记录只计一次。跨集重合属于防止评测泄漏的处理。", "",
              "|移除原因|行数|占全部 EWECT 原始行|","|---|---:|---:|"])
for reason, count in Counter(r["reason"] for r in dropped).items():
    lines.append(f"|{reason}|{count}|{count/len(raw):.4%}|")
# 测试集按官方频次评分；只统计组内重复，不改写样本或标签。
test_rows = read("clean/smp_test.csv")
frequencies = Counter(row["content"] for row in test_rows)
labels_by_text = {}
for row in test_rows:
    labels_by_text.setdefault(row["content"], set()).add(row["label"])
repeated = sum(count > 1 for count in frequencies.values())
extra = len(test_rows) - len(frequencies)
conflicting = sum(len(labels) > 1 for labels in labels_by_text.values())
lines.extend(["", "## 官方测试集内部重复", "",
              f"按清洗后正文完全相等分组，{len(test_rows):,} 行对应 {len(frequencies):,} 种正文。"
              f"{repeated} 种正文重复出现，共多出 {extra} 行（占测试集 {extra/len(test_rows):.2%}），单一正文最多出现 {max(frequencies.values())} 次。",
              f"重复正文中 {repeated-conflicting} 种标签一致，{conflicting} 种含多个标签。"
              "主评估保留官方测试集的全部记录，以沿用发布方的样本频次和标签。按正文只留首行会让冲突标签取决于文件顺序。",
              "因此逐行评分时，同一正文按出现次数参与计分。这属于测试集内部重复；训练、验证、测试之间已隔离完全相同的清洗后正文。"])
lines.extend(["", "## 清洗后六类情绪", "", "|标签|行数|占清洗后 EWECT|","|---|---:|---:|"])
for label, count in Counter(r["label"] for r in clean).most_common():
    lines.append(f"|{label}|{count}|{count/len(clean):.2%}|")
lines.extend(["", f"时间样本覆盖 {days[0]['date']} 至 {days[-1]['date']}，共 {len(days)} 个日历日，其中 {sum(int(r['missing_in_sample']) for r in days)} 天无样本。时间统计使用 created_at。",
              "", "按划分和场景的标签分布见 [标签统计](smp_label_dist.csv)。[时间覆盖图](weibocov_time_range.png) 表示按月抽样后的日、月条数。"])
(stats / "data_stat_result.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
figures = project / "report/figures"
figures.mkdir(parents=True, exist_ok=True)
for filename in ["smp_label_dist.png", "weibocov_time_range.png"]:
    shutil.copyfile(stats / filename, figures / filename)
