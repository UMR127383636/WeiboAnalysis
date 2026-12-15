"""在任意目录运行：python opinion_monitor/topic/topics.py"""
from pathlib import Path
import os
if not os.environ.get("EMOPULSE_ANALYSIS_ROOT"):
    raise SystemExit("Use python rebuild_timeline_bert.py for current BERT analysis.")
from collections import Counter
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

root=Path(__file__).resolve().parent
PACKAGE=root.parents[1]
def save(frame,name):
    frame.to_csv(root/(name+'.csv'),index=False)
d=pd.read_csv(PACKAGE/'model_train/out/weibocov_pred.csv',dtype={'_id':str})
stop=set((PACKAGE/'data/dict/stopwords_topic_current.txt').read_text(encoding='utf-8-sig').split())
docs=[[w for w in str(s).split() if w not in stop and re.fullmatch(r'[\u3400-\u9fff]+|HIV|COVID|SARS',w)] for s in d.tokens_filtered.fillna('')]
save(pd.DataFrame({'_id':d._id,'tokens_topic':[' '.join(words) for words in docs]}),'topic_tokens')
# Group copies of the same source post before fitting and validation.
# Preserve all posts and their comments in the final assignment.
source=d.tokens_filtered.fillna('').str.split(r'转发\s*理由',regex=True).str[0]
key=source.str.replace(r'http\s*:.*$', '',regex=True).str.replace(r'[^\w]+','',regex=True)
key=key.where(key.str.len()>=8,d.tokens_filtered.fillna('').str.replace(r'[^\w]+','',regex=True))
unique=np.flatnonzero(~key.duplicated())
train,test=train_test_split(unique,test_size=.2,random_state=42)
assert set(key.iloc[train]).isdisjoint(key.iloc[test])
save(pd.DataFrame([{"source_groups":len(unique),"train_groups":len(train),"validation_groups":len(test)}]),"source_groups")
print('Source groups / train / validation',len(unique),len(train),len(test),flush=True)
v=CountVectorizer(analyzer=str.split,min_df=5,max_df=.8)
texts=[' '.join(doc) for doc in docs]
v.fit([texts[i] for i in train])
X=v.transform(texts)
words=v.get_feature_names_out()
# Sliding-window boolean occurrence matrix for c_v (110-token windows).
rows=[]; cols=[]; n=0
for i in train:
    seq=docs[i]
    for start in range(max(1,len(seq)-109)):
        ids={v.vocabulary_[w] for w in seq[start:start+110] if w in v.vocabulary_}
        rows.extend([n]*len(ids)); cols.extend(ids); n+=1
windows=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(words))).tocsc()
def coherence(components):
    scores=[]
    for weights in components:
        m=windows[:,weights.argsort()[-15:]]
        joint=(m.T@m).toarray()/n
        p=joint.diagonal().copy()
        joint=joint.clip(1e-12)
        a=np.log(joint/np.outer(p,p))/-np.log(joint)
        total=a.sum(axis=0)
        scores.append(np.mean((a@total)/(np.linalg.norm(a,axis=1)*np.linalg.norm(total))))
    return np.mean(scores)
def model(k,seed):
    return LatentDirichletAllocation(n_components=k,learning_method='online',max_iter=5,max_doc_update_iter=35,random_state=seed,batch_size=512)
metrics=[]
for k in [8,10,12,15,20]:
    for seed in [17,42,73]:
        lda=model(k,seed).fit(X[train])
        metrics.append((k,seed,coherence(lda.components_),lda.perplexity(X[test])))
        print(metrics[-1],flush=True)
runs=pd.DataFrame(metrics,columns=['k','seed','coherence_c_v','perplexity'])
save(runs,'validation_runs')
summary=runs.groupby('k').agg(coherence_c_v=('coherence_c_v','mean'),perplexity=('perplexity','mean'),coherence_sd=('coherence_c_v','std'),perplexity_sd=('perplexity','std')).reset_index()
save(summary,'topic_coherence')
k=int(summary.loc[summary.coherence_c_v.idxmax(),'k'])
lda=model(k,42).fit(X[unique])
dist=lda.transform(X)
valid=np.asarray(X.sum(axis=1)).ravel()>0
topics=np.where(valid,dist.argmax(axis=1),-1)
save(pd.DataFrame({'_id':d._id,'topic_id':topics,'prob':np.where(valid,dist.max(axis=1),0)}),'doc_topic_dist')
keywords=[]
for j,weights in enumerate(lda.components_):
    for rank,i in enumerate(weights.argsort()[-15:][::-1],1):
        keywords.append((j,rank,words[i],weights[i]/weights.sum()))
save(pd.DataFrame(keywords,columns=['topic_id','rank','keyword','weight']),'topic_keywords')
d['topic_id']=topics
d=d.loc[valid].copy()
counts=pd.crosstab(d.topic_id,d.pred_label).reindex(columns='angry fear happy neutral sad surprise'.split(),fill_value=0)
ratios=counts.div(counts.sum(axis=1),axis=0)
table=ratios.assign(dominant_emotion=ratios.idxmax(axis=1))
table.insert(0,'n_posts',counts.sum(axis=1))
save(table.reset_index(),'topic_emotion_table')
d['month']=d.created_at.str[:7]
monthly=[]
for (month,topic),group in d.groupby(['month','topic_id']):
    freq=Counter(w for i in group.index for w in docs[i] if w in v.vocabulary_)
    monthly.append((month,topic,' '.join(w for w,_ in freq.most_common(10))))
save(pd.DataFrame(monthly,columns=['month','topic_id','keywords']),'topic_by_month_keywords')
for j,g in d.groupby('topic_id'):
    print(j,' '.join(w for t,r,w,p in keywords if t==j) ,g.content.iloc[0][:50])
print('Excluded empty',sum(~valid))
