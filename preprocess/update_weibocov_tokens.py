"""从预测表的 content 重新分词，仅更新 tokens_filtered 和结果清单中的预测表摘要。

在仓库根目录运行 python preprocess/update_weibocov_tokens.py
不依赖 data/clean，不调用 BERT。看板另读 analysis_tokens.csv，
修改共用词表后还需运行 rebuild_timeline_bert.py 并重启看板。
"""
import csv
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import jieba


ROOT = Path(__file__).resolve().parents[1]
DICTS = ROOT / "data/dict"
RESULT = ROOT / "bert_rdrop10_s42_results"
PRED = RESULT / "model_train/out/weibocov_pred.csv"
MANIFEST = RESULT / "manifest.json"

# 在分词前清除网址，包括无协议的短链和被截断的网址。限定网址字符，
# 防止把紧跟在链接后的中文、表情或转发正文一起删掉。
URL = re.compile(
    r"(?:https?://|(?<![a-z0-9.]))t\.cn/(?:[a-z0-9](?!\ufe0f?\u20e3))*"
    r"|https?://[a-z0-9_.-]*(?::[0-9]+)?(?:[/?#][a-z0-9_~./?&=%+:#-]*)?"
    r"|www\.[a-z0-9-]+\s+[a-z0-9-]+\.\s+(?:cn|com|net|org)\b"
    r"|(?:www\.[a-z0-9_.-]+|(?<![a-z0-9_.-])(?:[a-z0-9-]+\.)+"
    r"(?:cn|com|net|org|io|gov|edu|jp|cc)(?![a-z0-9-]))(?:[/?#][a-z0-9_~./?&=%+:#-]*)?",
    re.IGNORECASE | re.ASCII,
)
LAUGHTER = re.compile(r"哈{2,}")
# 此处只补充网址标记，不引入网络专用的其他停用词。
# 比较前转为小写，因此普通文本中的独立 T 也会被过滤。
URL_TOKENS = {"http", "https", "www", "com", "cn", "t"}


def load_tokenizer():
    tokenizer = jieba.Tokenizer()
    for name in ("covid_domain_words_v2.txt", "weibo_names.txt"):
        tokenizer.load_userdict(str(DICTS / name))
    stopwords = set((DICTS / "stopwords_topic_current.txt").read_text("utf-8-sig").split())
    return tokenizer, stopwords


def filter_content(text, tokenizer, stopwords):
    text = URL.sub(" ", text)
    return " ".join(
        word for word in tokenizer.cut(text)
        if word.strip() and word not in stopwords
        and word.lower() not in URL_TOKENS and not LAUGHTER.fullmatch(word)
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(target):
    tokenizer, stopwords = load_tokenizer()
    with PRED.open(encoding="utf-8-sig", newline="") as src, \
            target.open("w", encoding="utf-8-sig", newline="") as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst)
        header = next(reader)
        text, output = header.index("content"), header.index("tokens_filtered")
        writer.writerow(header)
        total = changed = 0
        for row in reader:
            tokens = filter_content(row[text], tokenizer, stopwords)
            changed += tokens != row[output]
            row[output] = tokens
            writer.writerow(row)
            total += 1
    return total, changed


def validate(target):
    """写回前自动检查列顺序、原文、预测值和分词过滤结果。"""
    with PRED.open(encoding="utf-8-sig", newline="") as old, \
            target.open(encoding="utf-8-sig", newline="") as new:
        before, after = csv.reader(old), csv.reader(new)
        header = next(before)
        if header != next(after):
            raise ValueError("CSV 表头发生变化")
        column = header.index("tokens_filtered")
        for a, b in zip(before, after, strict=True):
            words = b.pop(column).split()
            a.pop(column)
            if a != b:
                raise ValueError("分词列以外的数据发生变化")
            if any(w.lower() in URL_TOKENS or LAUGHTER.fullmatch(w) for w in words):
                raise ValueError("过滤结果仍含网址标记或连续笑声")


@contextmanager
def pending_file(destination):
    """在目标目录内生成临时文件，替换后沿用目录的默认访问权限。"""
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as f:
        path = Path(f.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def main():
    original = MANIFEST.read_bytes()
    manifest = json.loads(original)
    upgrade = manifest["timeline_upgrade"]
    old_hash = sha256(PRED)
    if not (old_hash == manifest["weibo_prediction_sha256"] == upgrade["source_prediction_sha256"]):
        raise ValueError("预测表与当前清单不一致，已停止写入")

    with pending_file(PRED) as target, pending_file(MANIFEST) as updated:
        total, changed = generate(target)
        if total != manifest["weibo_records"]:
            raise ValueError("预测表记录数与清单不一致")
        validate(target)
        print(f"共 {total} 条微博，分词变化 {changed} 条")
        if not changed:
            return

        # 清单记录整张 CSV 的摘要。仅分词列变化也要同步两处摘要。
        # 看板统计来自 content 和独立分析分词，现有图表的摘要在重建时更新。
        manifest["weibo_prediction_sha256"] = upgrade["source_prediction_sha256"] = sha256(target)
        updated.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
        if sha256(PRED) != old_hash or MANIFEST.read_bytes() != original:
            raise RuntimeError("处理期间原文件已变化，已停止写入")

        backups = ROOT / "_weibocov_tokens_backup.tmp"
        backups.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(dir=backups, prefix=old_hash[:12] + "-"))
        for path in (PRED, MANIFEST):
            shutil.copy2(path, backup / path.name)
        print(f"备份目录 {backup}")
        target.replace(PRED)
        try:
            updated.replace(MANIFEST)
        except BaseException:
            shutil.copyfile(backup / PRED.name, target)
            target.replace(PRED)
            raise
        print(f"已更新 {PRED}")


if __name__ == "__main__":
    main()
