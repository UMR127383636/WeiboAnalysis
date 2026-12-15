"""从清洗后的训练集选择分析样例。可用 --model 指定 LTP/tiny 的本地目录。"""
import argparse
import csv
from pathlib import Path

from ltp import LTP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="LTP/tiny")
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data"
    # 键由场景和原始训练 ID 组成，复现时使用同一批人工挑选的样例。
    keys = {("usual", "421"), ("virus", "9"), ("virus", "72")}
    with (data / "clean/smp_train.csv").open(encoding="utf-8-sig", newline="") as src:
        examples = [r for r in csv.DictReader(src) if (r["domain"], r["id"]) in keys]
    assert len(examples) == len(keys)
    result = LTP(args.model).pipeline([r["content"] for r in examples], tasks=["cws", "dep"])
    lines = ["# EWECT 依存句法分析样例", "",
             "输入为三个手选训练样例的完整正文。LTP/tiny 自行分词并预测依存关系；情绪标签来自 EWECT 人工标注。三条样例用于检查依存关系输出。",
             "", "读法：每行从当前词指向支配词，编号从 1 开始，0 表示虚拟根。HED 表示核心，SBV 主谓，VOB 动宾，ADV 状中，ATT 定中，COO 并列，WP 标点。"]
    for row, words, dep in zip(examples, result.cws, result.dep, strict=True):
        lines.extend(["", f"## train / {row['domain']} / {row['id']}（{row['label']}）",
                      "", row["content"], "", "|序号|词|支配词编号|支配词|关系|","|---:|---|---:|---|---|"])
        assert dep["head"].count(0) == 1
        for i, (word, head, rel) in enumerate(zip(words, dep["head"], dep["label"], strict=True), 1):
            assert 0 <= head <= len(words)
            lines.append(f"|{i}|{word}|{head}|{words[head-1] if head else 'ROOT'}|{rel}|")
    lines.extend(["", "## 复现", "", "安装 ltp==4.2.14，在项目目录运行 python preprocess/ltp_syntax_analysis.py。首次需要获取 LTP/tiny；已有模型时追加 --model 本地模型目录。实测环境为 Python 3.12、torch 2.6.0 和 transformers 4.41.2。"])
    (data / "stats/ltp_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
