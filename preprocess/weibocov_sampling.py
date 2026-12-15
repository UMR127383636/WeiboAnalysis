"""逐月流式读取原始月表，比较各月在原始语料和抽样语料中的占比。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow as pa
import pyarrow.csv as arrow_csv


PROJECT = Path(__file__).resolve().parents[1]
STATS = PROJECT / "data/stats"
RAW = PROJECT / "data/source/raw_eval_data/COV-Weibo2.0"


def count_records(path):
    # 正文可能有引号、逗号和换行；使用 CSV 解析器统计记录，仅保留 ID 列。
    with arrow_csv.open_csv(
        path, read_options=arrow_csv.ReadOptions(block_size=16 * 1024**2),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
        convert_options=arrow_csv.ConvertOptions(include_columns=["_id"], column_types={"_id": pa.string()}),
    ) as stream:
        return sum(batch.num_rows for batch in stream)


def main():
    with (STATS / "weibocov_monthly_counts.csv").open(encoding="utf-8-sig", newline="") as stream:
        sample = {row["month"]: int(row["sample_count"]) for row in csv.DictReader(stream)}
    months = sorted(sample)
    raw = []
    for month in months:
        raw.append(count_records(RAW / f"{month}.csv"))
        print(month, raw[-1], flush=True)
    counts = [sample[m] for m in months]
    raw_pct = [100*n/sum(raw) for n in raw]
    sample_pct = [100*n/sum(counts) for n in counts]
    with (STATS / "weibocov_sampling.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["month","raw_records","raw_share_pct","sample_records","sample_share_pct","sampling_rate_pct"])
        for m, n, a, k, b in zip(months, raw, raw_pct, counts, sample_pct):
            writer.writerow([m,n,round(a,5),k,round(b,5),round(100*k/n,6)])
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(12,5.8), layout="constrained")
    x = list(range(len(months)))
    ax.bar([i-.19 for i in x], raw_pct, width=.38, color="#266779", label=f"原始月表（共 {sum(raw):,} 条）")
    ax.bar([i+.19 for i in x], sample_pct, width=.38, color="#de9342", label=f"按月抽样（共 {sum(counts):,} 条）")
    ax.set_xticks(x, months, rotation=30, ha="right")
    ax.set_ylabel("该月占各自数据集的比例（%）")
    ax.set_title("原始微博集中在部分月份，按月抽样后各月占比接近", loc="left", fontsize=16)
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    out = PROJECT / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "weibocov_sampling.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
