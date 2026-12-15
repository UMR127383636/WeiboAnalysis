# WeiboAnalysis｜最终整合版

正式情绪识别与舆情系统使用 BERT R-Drop（seed 42）；TextCNN 为可运行的对照模型。保留最新 BERT 测试集 8,000 条预测、舆情 12,000 条预测、主题和时间线统计，以及 TextCNN 测试与误差分析。同步 2026-12-15 PR #2：删除独立互动分析模块，样本浏览仍保留互动量字段与排序。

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

## 数据与复现限制

数据组未上传完整新版行级清洗数据；现有 BERT 预测表含正式分析所用正文和样本信息。重新训练或运行依赖完整训练、验证和原始数据的脚本，需要另行提供对应输入。TextCNN 最新 D 组仅上传实验汇总，没有对应模型权重和词汇表；现有可运行 TextCNN 权重及其预测与 D 组分开保存，不冒充 D 组模型。BERT 仓库当前推理配置 max_length=128，与已保存预测的 manifest 一致，本次不擅自更改。主题名称仍待人工复核。

## 重建统计

`python rebuild_timeline_bert.py` 检查原始预测 SHA-256，使用新版词表重建主题、预警、阶段、共现网络及对应图表，不改变 BERT 权重、正文、标签和预测。旧版模型与重复生成产物已从本分支文件树移除，原分支历史保留。
