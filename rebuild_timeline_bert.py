"""用已有 BERT 预测重建话题、时序统计和图表，保留正式预测表。

看板按 _id 从 analysis_tokens.csv 加载分析分词。要单独更新正式预测表的
tokens_filtered，请运行 preprocess/update_weibocov_tokens.py。
"""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / "bert_rdrop10_s42_results"
WEIBO = "model_train/out/weibocov_pred.csv"
TEST = "model_train/out/member_results/pred_bert_rdrop10_s42_test.csv"
METRICS = "model_train/out/member_results/eval_bert.json"
WEIGHTS = "ef77a104b84e606ca60e207b038b35abcd96735282847cb71577e5859bf8661c"
DICTS = ["covid_domain_words_v2.txt","weibo_names.txt","stopwords_topic_current.txt"]
TIMELINE = ["weekly_stats.csv","alerts.csv","alert_control.csv","stages.csv","stage_selection.csv","stage_stability.csv","stages_k4_sensitivity.csv","cooc_nodes.csv","cooc_edges.csv","cooc_communities.csv","stage_cooc_nodes.csv","stage_network_summary.csv"]
TOPIC = ["analysis_tokens.csv","source_groups.csv","topic_tokens.csv","doc_topic_dist.csv","topic_name.csv","topic_keywords.csv","topic_emotion_table.csv","topic_month_share.csv","topic_coherence.csv","topic_examples.csv","duplicate_sensitivity.csv","validation_runs.csv","topic_by_month_keywords.csv"]
LABELS = ["angry","fear","happy","neutral","sad","surprise"]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check(cond,message):
    if not cond: raise ValueError(message)

def main():
    import pandas as pd
    import numpy as np
    import jieba
    # Check all downstream dependencies before starting the expensive LDA fit.
    import ruptures
    import scipy
    import statsmodels
    import networkx
    import sklearn
    import matplotlib
    import PIL
    manifest_path=RESULT/"manifest.json"
    m=json.loads(manifest_path.read_text(encoding="utf-8"))
    check(m.get("completed") is True and m.get("model")=="bert_rdrop10_s42" and m.get("weights_sha256")==WEIGHTS and m.get("weibo_records")==12000 and m.get("test_records")==8000,"Unexpected BERT manifest")
    for rel,key in [(WEIBO,"weibo_prediction_sha256"),(TEST,"test_prediction_sha256")]:
        check(sha(RESULT/rel)==m.get(key),"Prediction hash mismatch: "+rel)
    metrics=json.loads((RESULT/METRICS).read_text(encoding="utf-8"))
    check(metrics.get("model")==m["model"] and metrics.get("weights_sha256")==WEIGHTS,"Metric model mismatch")
    pred=pd.read_csv(RESULT/WEIBO,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    check(len(pred)==12000 and pred["_id"].is_unique and pred["_id"].str.strip().ne("").all(),"Invalid sample IDs")
    check(pred.pred_label.isin(LABELS).all() and pred.content.str.strip().ne("").all(),"Invalid BERT input/labels")
    dict_dir=ROOT/"data/dict"
    tokenizer=jieba.Tokenizer()
    for name in DICTS[:2]: tokenizer.load_userdict(str(dict_dir/name))
    stop=set((dict_dir/DICTS[2]).read_text(encoding="utf-8-sig").split())
    # 只去掉整词笑声，保留“娃哈哈”等含其他字的词，不改原文和情绪预测。
    laughter = re.compile(r"哈{2,}")
    filtered = [
        " ".join(w for w in tokenizer.cut(text) if w.strip() and w not in stop and not laughter.fullmatch(w))
        for text in pred.content
    ]
    token_df=pd.DataFrame({"_id":pred["_id"],"tokens_analysis":filtered})
    print("New analysis tokens generated. Predictions remain unchanged.",flush=True)
    with tempfile.TemporaryDirectory(prefix=".bert_latest_",dir=ROOT) as tmp:
        stage=Path(tmp); monitor=stage/"opinion_monitor"; topic=monitor/"topic"; timeline=monitor/"timeline"; figures=monitor/"figures"
        for folder in (topic,timeline,figures,stage/"data/dict"): folder.mkdir(parents=True,exist_ok=True)
        for name in DICTS: shutil.copy2(dict_dir/name,stage/"data/dict"/name)
        # 下游脚本按旧接口读取 tokens_filtered。仅在临时表中填入分析分词，
        # 让离线时序统计和看板使用同一批词，再由 clean_tokens 追加网络停用词。
        derived=pred.copy(); derived["tokens_filtered"]=filtered
        dest=stage/WEIBO; dest.parent.mkdir(parents=True,exist_ok=True); derived.to_csv(dest,index=False,encoding="utf-8-sig")
        token_df.to_csv(topic/"analysis_tokens.csv",index=False,encoding="utf-8-sig")
        for p in (ROOT/"opinion_monitor/topic").glob("*.py"): shutil.copy2(p,topic/p.name)
        env=dict(os.environ,EMOPULSE_ANALYSIS_ROOT=str(stage),MPLBACKEND="Agg",PYTHONUTF8="1")
        def run(path):
            print("RUN",path.name,flush=True)
            subprocess.run([sys.executable,str(path)],cwd=stage,env=env,check=True)
        # Checkpoint successful topic outputs locally, outside the tracked working tree.
        # Invalidate if prediction bytes, dictionaries, topic code or package versions change.
        from importlib.metadata import version
        cache_parent=ROOT/".git"/"emopulse_topic_cache"
        cache_key=hashlib.sha256(json.dumps({
            "prediction":m["weibo_prediction_sha256"],
            "dictionaries":{n:sha(dict_dir/n) for n in DICTS},
            "topic_code":{p.name:sha(p) for p in sorted((ROOT/"opinion_monitor/topic").glob("*.py"))},
            "analysis_tokens":sha(topic/"analysis_tokens.csv"),
            "versions":{n:version(n) for n in ("numpy","pandas","jieba","scipy","scikit-learn","matplotlib","Pillow")},
            "python":sys.version,
            "schema":1,
        },sort_keys=True).encode("utf-8")).hexdigest()
        cache=cache_parent/cache_key
        def cached_outputs():
            if not (ROOT/".git").is_dir(): return None
            try:
                record=json.loads((cache/"complete.json").read_text(encoding="utf-8"))
                required={"topic/"+n for n in TOPIC}|{"topic/analysis_zh.md","figures/fig_model_selection.png","figures/fig_topic_emotion_heatmap.png","figures/fig_topic_share.png"}
                if not required.issubset(record): return None
                if not all(sha(cache/rel)==digest for rel,digest in record.items()): return None
                return record
            except (OSError,ValueError,TypeError): return None
        cached=cached_outputs()
        if cached:
            for rel in cached:
                dest=monitor/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(cache/rel,dest)
            shutil.copy2(topic/"analysis_zh.md",monitor/"analysis_zh.md")
            assignments=pd.read_csv(topic/"doc_topic_dist.csv",dtype={"_id":str})
            check(assignments["_id"].is_unique and set(assignments["_id"])==set(pred["_id"]),"Cached topic assignment IDs mismatch")
            active=sorted(assignments.loc[assignments.topic_id>=0,"topic_id"].unique())
            print("Reusing verified LDA checkpoint.",flush=True)
        else:
            run(topic/"topics.py")
            assignments=pd.read_csv(topic/"doc_topic_dist.csv",dtype={"_id":str})
            check(assignments["_id"].is_unique and set(assignments["_id"])==set(pred["_id"]),"Topic assignment IDs mismatch")
            active=sorted(assignments.loc[assignments.topic_id>=0,"topic_id"].unique())
            kw=pd.read_csv(topic/"topic_keywords.csv")
            names=[]
            for j in active:
                words=kw[kw.topic_id==j].sort_values("rank").keyword.astype(str).head(3)
                names.append({"topic_id":int(j),"topic_name":f"主题{j+1}："+ " / ".join(words),"name_status":"关键词暂定名，待人工复核"})
            pd.DataFrame(names).to_csv(topic/"topic_name.csv",index=False,encoding="utf-8-sig")
            run(topic/"review.py"); run(topic/"figures.py"); run(topic/"report.py")
            shutil.copy2(monitor/"analysis_zh.md",topic/"analysis_zh.md")
            if (ROOT/".git").is_dir():
                cache_parent.mkdir(parents=True,exist_ok=True)
                if cache.exists(): shutil.rmtree(cache)
                cache.mkdir()
                record={}
                for folder in (topic,figures):
                    for source in folder.iterdir():
                        if not source.is_file() or source.suffix not in (".csv",".png",".md"): continue
                        rel=source.relative_to(monitor).as_posix()
                        dest=cache/rel
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(source,dest)
                        record[rel]=sha(dest)
                (cache/"complete.json").write_text(json.dumps(record,sort_keys=True),encoding="utf-8")
                print("LDA checkpoint saved locally.",flush=True)
        run(ROOT/"opinion_monitor/timeline/run_timeline.py")
        for folder,outputs in [(topic,TOPIC),(timeline,TIMELINE)]:
            for name in outputs: check((folder/name).is_file(),"Missing output "+name)
        for name in ["weekly_stats.csv","stages.csv"]:
            check(int(pd.read_csv(timeline/name).n_posts.sum())==len(pred),"Count mismatch "+name)
        emotions=pd.read_csv(topic/"topic_emotion_table.csv")
        check(int(emotions.n_posts.sum())==int((assignments.topic_id>=0).sum()),"Topic count mismatch")
        check(np.allclose(emotions[LABELS].sum(axis=1),1),"Topic shares mismatch")
        check(set(emotions.topic_id)==set(active),"Topic name mismatch")
        for rel,key in [(WEIBO,"weibo_prediction_sha256"),(TEST,"test_prediction_sha256")]: check(sha(RESULT/rel)==m[key],"Original prediction changed")
        for folder in (topic,timeline):
            for p in folder.glob("*.py"): p.unlink()
            shutil.rmtree(folder/"__pycache__",ignore_errors=True)
        required_figs=["fig_alert_control.png","fig_cooc_network.png","fig_cooc_stage_compare.png","fig_stages.png","fig_weekly_emotion.png","fig_weekly_volume.png","fig_model_selection.png","fig_topic_emotion_heatmap.png","fig_topic_share.png"]
        for name in required_figs: check((figures/name).is_file(),"Missing figure "+name)
        m["topic_assignment_reused"]=False
        m["topic_emotions_and_timeline_recomputed"]=True
        m["timeline_upgrade"]={"completed":True,"source_prediction_sha256":m["weibo_prediction_sha256"],"outputs":{n:sha(timeline/n) for n in TIMELINE},"topic_outputs":{n:sha(topic/n) for n in TOPIC},"figures":{p.name:sha(p) for p in figures.glob("*.png")},"dictionaries":{n:sha(dict_dir/n) for n in DICTS},"source_code":{p.relative_to(ROOT).as_posix():sha(p) for folder in ("topic","timeline") for p in sorted((ROOT/"opinion_monitor"/folder).glob("*.py"))},"new_model_inference":False,"topic_names":"keyword-generated, pending human review"}
        old=RESULT/"opinion_monitor"; backup=stage/"previous_opinion_monitor"; new_manifest=stage/"manifest.json"
        new_manifest.write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        old.rename(backup)
        try:
            monitor.rename(old); new_manifest.replace(manifest_path)
        except BaseException:
            if old.exists(): shutil.rmtree(old)
            backup.rename(old); raise
    print("Completed: BERT-only analytics; original predictions unchanged.",flush=True)

if __name__=="__main__": main()
