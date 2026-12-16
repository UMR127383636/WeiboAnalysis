# 微博舆情分析系统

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

打开[本地看板](http://127.0.0.1:8502/)，在“舆情看板”中选择“共现网络”。已有结果通过校验即可展示，无需重新训练、推理或拟合 LDA。以后可从仓库根目录运行 `.\首次运行.ps1`。

## 更新分词和看板

- 只更新预测表中的 `tokens_filtered` 时，运行 `preprocess/update_weibocov_tokens.py`。
- 看板按微博 ID 读取独立的分析分词。更改共用词表后，先更新预测表，再运行 `rebuild_timeline_bert.py` 并重启看板。仅修改网络补充停用词时可跳过预测表更新。

完整命令、过滤范围和校验失败的处理方法见[舆情系统使用说明](docs/使用说明_舆情组.md)。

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
