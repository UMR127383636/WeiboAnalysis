"""按微博发布时间统计已清洗样本的日、月覆盖。"""
import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "stats"


def write_table(name, fields, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    counts = Counter()
    with (DATA / "clean/weibocov_clean_time.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts[datetime.fromisoformat(row["created_at"]).date()] += 1
    first, last = min(counts), max(counts)
    # 补齐首尾之间的日历日期，缺样日也进入日表，样本数记为零。
    dates = [first + timedelta(days=i) for i in range((last-first).days + 1)]
    months = sorted({d.strftime("%Y-%m") for d in dates})
    missing = [d for d in dates if counts[d] == 0]
    OUT.mkdir(parents=True, exist_ok=True)
    write_table("weibocov_daily_counts.csv", ["date", "sample_count", "missing_in_sample"],
                [(d, counts[d], int(d in missing)) for d in dates])
    monthly = []
    for month in months:
        days = [d for d in dates if d.strftime("%Y-%m") == month]
        gaps = [d for d in days if not counts[d]]
        monthly.append((month, sum(counts[d] for d in days), len(days), len(days)-len(gaps),
                        len(gaps), " ".join(map(str, gaps))))
    write_table("weibocov_monthly_counts.csv",
                ["month", "sample_count", "days_in_range", "covered_days", "missing_days", "missing_dates"], monthly)
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, (daily, monthly_ax) = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"Weibo-COV 样本时间覆盖 · {counts.total():,} 条微博", fontsize=17)
    daily.bar(dates, [counts[d] for d in dates], width=1, color="#257576")
    daily.scatter(missing, [0]*len(missing), marker="x", s=20, color="#b34e21", label="当天无样本")
    daily.legend()
    daily.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    daily.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    daily.set_ylabel("每日样本数（条）")
    bars = monthly_ax.bar(months, [row[1] for row in monthly], color="#416989")
    monthly_ax.bar_label(bars, padding=3)
    monthly_ax.margins(y=.15)
    monthly_ax.set_ylabel("每月样本数（条）")
    monthly_ax.set_xlabel("发布月份（按月抽样，柱高仅表示入样条数）")
    fig.savefig(OUT / "weibocov_time_range.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
