from pathlib import Path
import os
if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
    raise SystemExit("Use python rebuild_timeline_bert.py for current BERT analysis.")
import pandas as pd
root=Path(__file__).resolve().parent
p=pd.read_csv(root.parents[1]/'model_train/out/weibocov_pred.csv',dtype={'_id':str})
a=pd.read_csv(root/'doc_topic_dist.csv',dtype={'_id':str})
assert p._id.is_unique and a._id.is_unique and set(p._id)==set(a._id)
d=p.merge(a,on='_id',validate='one_to_one')
labels=['angry','fear','happy','neutral','sad','surprise']
assert d.pred_label.isin(labels).all()
counts=pd.crosstab(d.loc[d.topic_id>=0,'topic_id'],d.loc[d.topic_id>=0,'pred_label']).reindex(columns=labels,fill_value=0)
ratio=counts.div(counts.sum(axis=1),axis=0)
t=ratio.assign(dominant_emotion=ratio.idxmax(axis=1))
t.insert(0,'n_posts',counts.sum(axis=1))
t.reset_index().to_csv(root/'topic_emotion_table.csv',index=False,encoding='utf-8-sig')
print('Updated topic emotions using BERT R-Drop:',int(t.n_posts.sum()))
