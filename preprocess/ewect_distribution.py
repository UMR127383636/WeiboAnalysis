"""按最终模型输入统计样本；在项目目录运行 python preprocess/ewect_distribution.py。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

data = Path(__file__).resolve().parents[1] / "data"
out = data / "stats"
splits = ["train", "val", "test"]
labels = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
frames = []
for split in splits:
    frame = pd.read_csv(data / "clean" / f"smp_{split}.csv", usecols=["split", "domain", "label"])
    assert frame["split"].eq(split).all() and set(frame["label"]) == set(labels)
    frames.append(frame)
all_rows = pd.concat(frames)
groups = {"all": all_rows}
groups.update({key: group for key, group in all_rows.groupby("split")})
groups.update({key: group for key, group in all_rows.groupby("domain")})
groups.update({f"{s}/{d}": g for (s, d), g in all_rows.groupby(["split", "domain"])})
counts = pd.DataFrame({name: group.label.value_counts() for name, group in groups.items()}).T
counts = counts.reindex(columns=labels).fillna(0).astype(int)
# 各组按自己的样本总数归一化，使不同规模的场景可以比较。
percent = counts.div(counts.sum(axis=1), axis=0) * 100
records = [(name, label, int(counts.loc[name,label]), len(groups[name]), round(percent.loc[name,label],3))
           for name in groups for label in labels]
pd.DataFrame(records, columns=["group","label","count","group_total","percent"]).to_csv(
    out / "smp_label_dist.csv", index=False, encoding="utf-8-sig")
plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for ax, names, title, legends in [
    (axes[0], splits, "各数据划分的情绪分布", ["训练","验证","测试"]),
    (axes[1], ["usual","virus"], "通用与疫情场景的情绪分布（合并三个划分）", ["通用","疫情"]),
]:
    percent.loc[names].T.plot.bar(ax=ax, rot=0, width=.78, color=["#16697a","#df9140","#775da6"][:len(names)])
    ax.set_title(title)
    ax.set_ylabel("组内占比（%）")
    ax.legend(legends)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
axes[1].set_xticklabels(["愤怒","恐惧","高兴","中性","悲伤","惊讶"])
fig.tight_layout()
fig.savefig(out / "smp_label_dist.png", dpi=180)
print(counts.to_string())
