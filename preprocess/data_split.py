"""按官方 split 导出三个集合，也可从 smp_clean_all.csv 单独重建。"""
import csv
from pathlib import Path


def export_splits(rows, directory):
    """保留行顺序和官方划分，避免重新随机抽样。"""
    splits = ("train", "val", "test")
    if {row["split"] for row in rows} != set(splits):
        raise ValueError("划分字段应包含 train、val、test")
    for split in splits:
        target = directory / f"smp_{split}.csv"
        tmp = target.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(row for row in rows if row["split"] == split)
        tmp.replace(target)


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[1] / "data/clean"
    with (directory / "smp_clean_all.csv").open(encoding="utf-8-sig", newline="") as source:
        export_splits(list(csv.DictReader(source)), directory)
