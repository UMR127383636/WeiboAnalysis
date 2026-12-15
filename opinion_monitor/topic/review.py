"""Run after topics.py. Export examples and a duplicate-sensitivity check."""
from pathlib import Path
import os
if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
    raise SystemExit("Use python rebuild_timeline_bert.py for current BERT analysis.")
import pandas as pd
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parents[1]
folder=Path(__file__).resolve().parent
PACKAGE=root.parent
d=pd.read_csv(PACKAGE/'model_train/out/weibocov_pred.csv',dtype={'_id':str})
d=d.merge(pd.read_csv(folder/'doc_topic_dist.csv',dtype={'_id':str}),validate='one_to_one')
source=d.tokens_filtered.fillna('').str.split(r'转发\s*理由',regex=True).str[0]
key=source.str.replace(r'http\s*:.*$','',regex=True).str.replace(r'[^\w]+','',regex=True)
d['source_group']=key.where(key.str.len()>=8,d.tokens_filtered.fillna('').str.replace(r'[^\w]+','',regex=True))
unique=d.drop_duplicates('source_group')
valid=unique[unique.topic_id>=0]
rows=[]
for j,g in valid.groupby('topic_id'):
    samples={'high_probability':g.nlargest(2,'prob'),'random':g.sample(min(3,len(g)),random_state=42)}
    for method,sub in samples.items():
        for _,r in sub.iterrows():
            rows.append((j,method,r._id,r.created_at,r.prob,r.pred_label,str(r.content)[:220]))
pd.DataFrame(rows,columns=['topic_id','selection','_id','created_at','topic_prob','pred_label','excerpt']).to_csv(folder/'topic_examples.csv',index=False)
t=pd.read_csv(folder/'topic_emotion_table.csv').set_index('topic_id')
labels=['angry','fear','happy','neutral','sad','surprise']
ratio=pd.crosstab(valid.topic_id,valid.pred_label,normalize='index').reindex(columns=labels,fill_value=0)
check=pd.DataFrame({'all_posts':t.n_posts,'unique_sources':valid.topic_id.value_counts(),'all_dominant':t.dominant_emotion,'unique_dominant':ratio.idxmax(axis=1),'max_change_pp':100*(ratio-t[labels]).abs().max(axis=1)})
check.to_csv(folder/'duplicate_sensitivity.csv',index_label='topic_id')
metrics=pd.read_csv(folder/'topic_coherence.csv')
fig,axes=plt.subplots(1,2,figsize=(8,3.4))
for ax,field,sd,label in zip(axes,['coherence_c_v','perplexity'],['coherence_sd','perplexity_sd'],['Topic coherence (higher is better)','Validation perplexity (lower is better)']):
    ax.errorbar(metrics.k,metrics[field],yerr=metrics[sd],fmt='o-',color='#21696d',capsize=3)
    ax.set(xlabel='Number of topics',ylabel=label,xticks=metrics.k)
fig.tight_layout()
fig.savefig(root/'figures/fig_model_selection.png',dpi=180)
# Distinguish monthly vocabulary shifts from changes in topic prevalence.
monthly=d[d.topic_id>=0].copy()
monthly['month']=monthly.created_at.str[:7]
monthly_counts=pd.crosstab(monthly.month,monthly.topic_id)
monthly_shares=monthly_counts.div(monthly_counts.sum(axis=1),axis=0)
monthly_summary=monthly_counts.stack().rename('n_posts').to_frame()
monthly_summary['share_in_month']=monthly_shares.stack()
monthly_summary.to_csv(folder/'topic_month_share.csv')
