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
| model_train/baseline_textcnn_d/ | 最新 TextCNN D 模型，s42 为主对照，s17/s73 为补充实验 |
| model_train/baseline/ | 最新 s42 检查点兼容路径及训练、预测脚本 |
| model_train/legacy_textcnn/ | 旧版 TextCNN 权重、指标与图表，仅供历史复现 |
| model_train/results_textcnn_d/ | 最新 TextCNN 三种子测试指标、预测、误差分析、舆情敏感性分析 |
| model_train/out/member_results/ | 最新 s42 TextCNN 测试预测和指标兼容路径 |
| model_train/out/error_analysis/ | TextCNN 误差分析 |
| bert_rdrop10_s42_results/ | 正式 BERT 预测、评估与系统统计 |
| opinion_monitor/ | 系统代码；app.py 为唯一入口 |
| data/dict/ | 数据清洗、TextCNN 配套及最新版主题词表 |
| data/clean/ | 最新过滤后的训练、验证、测试及 Weibo-COV 输入数据 |
| data/stats/、preprocess/ | 数据统计、最新词频与关键词排名、预处理复现 |
| docs/research/ | 最新 TextCNN 四组删词实验及词表说明 |
| report/ | 最新 TextCNN 训练与误差分析报告、TextCNN 与 BERT 对比报告及图表 |

统一推理接口：`model_train.model_infer_api.predict_texts(texts, model_name="bert")`；TextCNN 对照使用 `model_name="textcnn"`。


## TextCNN 最新 D 版（2026-12-16）

正式看板仍使用 BERT R-Drop；本次更新 TextCNN 对照模型，不改 BERT 权重、预测结果或看板配置。

- 新模型：`model_train/baseline_textcnn_d/s42/save_model/baseline_best.pth`，输入列为 `tokens_textcnn_d`，配套词表为 `data/dict/stopwords_textcnn_d.txt`。
- `model_name="textcnn"` 或 `"textcnn_d"` 指向新模型；`model_name="textcnn_baseline"` 指向归档旧模型。
- 新模型测试集（8,000 条）Accuracy 0.6735，整体 Macro-F1 0.6030；Usual 与 Virus Macro-F1 等权均值 0.5831。旧版整体 Macro-F1 0.6607，保留于历史目录。
- [训练与误差分析报告](report/中文微博六类情绪分类_TextCNN训练与误差分析报告.docx) · [TextCNN 与 BERT 对比报告](report/TextCNN与BERT对比报告.docx) · [详细复现说明](docs/research/TextCNN最新训练版.md)

```powershell
python -m model_train.model_infer_api --model textcnn --text "今天解封了，太开心了"
python -m model_train.baseline.predict_baseline --limit 10
python -m model_train.eval_textcnn_d
python -m model_train.sensitivity_analysis .
```

批量已有分词推理时将 `text_col` 指定为 `tokens_textcnn_d`；自由文本保持默认 `content`，接口自动分词。

## 数据与批量推理接口

`data/clean/weibocov_current.csv` 是未附带模型预测的 12,000 条输入数据（保留全部非预测字段）。正式 BERT 与 TextCNN 的预测文件分别在 `bert_rdrop10_s42_results/model_train/out/` 和 `model_train/results_textcnn_d/`；看板仍读取正式 BERT 文件。

```python
import pandas as pd
from model_train.model_infer_api import batch_predict_dataframe

df = pd.read_csv("data/clean/weibocov_current.csv", dtype={"_id": str}, keep_default_na=False)
bert = batch_predict_dataframe(df, text_col="content", model_name="bert")
textcnn = batch_predict_dataframe(df, text_col="tokens_textcnn_d", model_name="textcnn")
```

批量推理保留 `_id` / `id`、正文和原始元数据，生成 `pred_label`、`confidence`、六类 `prob_*`。为兼容舆情分析脚本，同时同步 `score` 与 `p_*`，两套字段数值完全一致；再次推理会同时覆盖两套预测字段。BERT 拒绝使用预分词列，新 TextCNN 只接受与 D 检查点对应的预分词列。新生成结果与已发布的正式结果分开保存，不覆盖模型权重或正式预测表。

不安装模型运行依赖即可检查批量字段契约：`python -m unittest discover -s tests`（需要 pandas、numpy）。实际推理仍需按首次运行说明安装依赖并取得 LFS 权重。
