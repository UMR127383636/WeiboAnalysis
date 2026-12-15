"""Generate a report only from current BERT results, not historical constants."""
import os
from pathlib import Path
import pandas as pd

if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
    raise SystemExit("Use python rebuild_timeline_bert.py.")
folder = Path(__file__).resolve().parent
root = folder.parent
def read(name): return pd.read_csv(folder/(name+".csv"))
metrics=read("topic_coherence"); best=metrics.loc[metrics.coherence_c_v.idxmax()]
groups=read("source_groups").iloc[0]
assign=read("doc_topic_dist"); t=read("topic_emotion_table"); names=read("topic_name")
check=read("duplicate_sensitivity")
labels=["angry","fear","happy","neutral","sad","surprise"]
zh=dict(zip(labels,["愤怒","恐惧","开心","中性","悲伤","惊讶"]))
assert len(assign)==assign._id.nunique()==12000
assert set(names.topic_id)==set(t.topic_id)
assert int(t.n_posts.sum())==int((assign.topic_id>=0).sum())
assert (t[labels].sum(axis=1)-1).abs().max()<.001
lines=["# 微博话题与预测情绪（BERT R-Drop）","",
"基于 BERT R-Drop（seed 42）已有预测，使用新版疫情词典、人名词典和主题停用词表重新分词并拟合 LDA。主题名称为关键词暂定名，需人工复核。","",
f"全部 {len(assign)} 条记录，归组后 {int(groups.source_groups)} 组，训练 {int(groups.train_groups)} 组，验证 {int(groups.validation_groups)} 组。",
f"按验证主题一致性选 K={int(best.k)}；平均 c_v={best.coherence_c_v:.4f}。","",
"|主题数|一致性均值|验证困惑度均值|","|---:|---:|---:|"]
for r in metrics.itertuples(): lines.append(f"|{r.k}|{r.coherence_c_v:.4f}|{r.perplexity:.2f}|")
lines+=["","|话题暂定名|样本数|主导预测情绪|主导占比|","|---|---:|---|---:|"]
for _,r in t.merge(names,on="topic_id",validate="one_to_one").sort_values("n_posts",ascending=False).iterrows():
    lines.append(f"|{r.topic_name}|{int(r.n_posts)}|{zh[r.dominant_emotion]}|{r[r.dominant_emotion]:.1%}|")
lines+=["",f"有效话题分配记录 {int(t.n_posts.sum())} 条；其余标记为 -1。",f"去除重复来源后，主导情绪一致的话题数为 {int((check.all_dominant==check.unique_dominant).sum())}/{len(check)}。","", "结果仅描述抽样微博中模型预测的情绪及文本话题，不代表全网用户的真实情绪。"]
(root/"analysis_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
