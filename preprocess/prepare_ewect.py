"""生成分词输入；默认处理 EWECT，传入 --dataset cov 可处理微博时间样本。"""
import argparse
import csv
from pathlib import Path

import jieba
from data_split import export_splits


DATA = Path(__file__).resolve().parents[1] / "data"


def tokenize(text, stopwords):
    # 两个数据集共用这个函数，保留未过滤和过滤后的词序列供模型选择。
    tokens = [word for word in jieba.cut(text) if word.strip()]
    filtered = [word for word in tokens if word not in stopwords]
    return " ".join(tokens), " ".join(filtered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ewect", "cov"], default="ewect")
    dataset = parser.parse_args().dataset
    stopwords = set((DATA / "dict/stopwords.txt").read_text(encoding="utf-8").splitlines())
    output = DATA / "clean"
    output.mkdir(exist_ok=True)
    # 先更新唯一总表，再按官方划分导出，避免更换停用词后总表与分表不一致。
    name = "smp_clean_all.csv" if dataset == "ewect" else "weibocov_clean_time.csv"
    tmp = output / (name + ".tmp")
    count = empty = 0
    with (DATA / "clean" / name).open(encoding="utf-8-sig", newline="") as source, tmp.open(
        "w", encoding="utf-8-sig", newline=""
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=list(dict.fromkeys(reader.fieldnames + ["tokens", "tokens_filtered"])))
        writer.writeheader()
        for row in reader:
            row["tokens"], row["tokens_filtered"] = tokenize(row["content"], stopwords)
            empty += not row["tokens_filtered"]
            writer.writerow(row)
            count += 1
    tmp.replace(output / name)
    print(f"{name}: {count} rows, {empty} empty after filtering")
    if dataset == "ewect":
        with (output / name).open(encoding="utf-8-sig", newline="") as source:
            export_splits(list(csv.DictReader(source)), output)



if __name__ == "__main__":
    main()
