

## Windows 首次运行

```powershell
git lfs install
git clone https://github.com/UMR127383636/WeiboAnalysis.git
cd WeiboAnalysis
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0
.\.venv\Scripts\python.exe -m pip install "numpy==1.26.4" -r requirements-inference.txt
.\.venv\Scripts\python.exe -m streamlit run opinion_monitor/app.py --server.port 8502
```

访问 http://localhost:8502。系统先校验结果清单；如提示统计未就绪，运行 `python rebuild_timeline_bert.py` 后重启。已保存的统计若通过校验则无需重新训练、推理或拟合 LDA。

## 文件结构

| 路径 | 用途 |
|---|---|
| model_train/bert/save_model/bert_rdrop10_s42/ | 最终 BERT 权重及 tokenizer |
| model_train/baseline/ | 可用 TextCNN 权重、配套词汇表和训练记录 |
| model_train/out/member_results/ | TextCNN 测试预测和指标 |
| model_train/out/error_analysis/ | TextCNN 误差分析 |
| bert_rdrop10_s42_results/ | 正式 BERT 预测、评估与系统统计 |
| opinion_monitor/ | 系统代码；app.py 为唯一入口 |
| data/dict/ | 数据清洗、TextCNN 配套及最新版主题词表 |
| data/stats/、preprocess/ | 数据统计与预处理复现 |
| docs/research/ | 最新 TextCNN 四组删词实验及词表说明 |
| report/figures/ | 数据及 TextCNN 图表 |

统一推理接口：`model_train.model_infer_api.predict_texts(texts, model_name="bert")`；TextCNN 对照使用 `model_name="textcnn"`。
