"""从任意工作目录核验交接数据；--source 额外校验约 41 GB 的原始文件。"""
import argparse
import csv
from datetime import datetime
from hashlib import file_digest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def verify_tables():
    clean = ROOT / "data/clean"
    texts = set()
    for split, expected in [("train", 34038), ("val", 3858), ("test", 8000)]:
        with (clean / f"smp_{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        current = {row["content"] for row in rows}
        if len(rows) != expected or texts & current or any(r["split"] != split for r in rows):
            raise ValueError(f"{split} 的行数、划分或正文重合检查失败")
        texts.update(current)
    with (clean / "weibocov_clean_time.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 12000 or len({r["_id"] for r in rows}) != len(rows):
        raise ValueError("时间样本条数或 ID 唯一性检查失败")
    for row in rows:
        datetime.fromisoformat(row["created_at"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    verify_tables()
    if args.source:
        # 清单使用相对于交接包根目录的路径，复制到其他磁盘后也可校验。
        for line in (ROOT / "docs/source-sha256.txt").read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            with (ROOT / relative).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"原始文件校验失败：{relative}")
    print("Verification passed.")
