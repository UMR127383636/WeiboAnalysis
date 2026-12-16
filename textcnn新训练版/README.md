# TextCNN 新训练版模型与报告包

打包日期：2026-12-16

本文件夹包含 TextCNN 新训练版模型（主模型 seed=42，另含 17/73 三种子实验）、全部结果、训练数据、配套词典、相关代码以及两份 Word 报告。

## 目录结构

| 目录/文件 | 内容 |
|---|---|
| `报告/中文微博六类情绪分类_TextCNN训练与误差分析报告.docx` | TextCNN 训练与误差分析报告 |
| `报告/TextCNN与BERT对比报告.docx` | TextCNN 与 BERT R-Drop 对比报告（含测试集误差交集、下游舆情敏感性分析） |
| `模型/baseline_textcnn_d/` | 三种子训练产物：`s17/`、`s42/`、`s73/`，每个目录含 `save_model/baseline_best.pth`、`vocab.json`、`config.json`、训练日志、历史与指标 |
| `结果/results_textcnn_d/` | 测试集预测与评估、D 格式指标表、误差分析、图表、以及 `sensitivity/` 敏感性分析结果 |
| `数据/` | 训练与推理输入数据（`smp_train.csv`、`smp_val.csv`、`smp_test.csv`、`weibocov_current.csv`、`全语料词频.csv`、`关键词排名.csv`）及配套停用词表 `stopwords_textcnn_v1.txt`、`stopwords_textcnn_d.txt` |
| `代码/model_train/` | 本次使用/修改的代码：`common.py`、`model_infer_api.py`、`error_analysis.py`、`eval_textcnn_d.py`、`sensitivity_analysis.py`、`build_textcnn_d_report.py`、`build_compare_report.py`，以及 `baseline/train_baseline.py`、`baseline/predict_baseline.py` |

## 主模型与结果

- 主模型：`模型/baseline_textcnn_d/s42/save_model/baseline_best.pth`（seed=42，与 BERT R-Drop 对齐）
- 输入列：`tokens_textcnn_d`；词表规模 30,576；参数量 4,031,034；最大长度 96
- 测试集（8,000 条）：Accuracy 0.6735，Macro-F1 0.6030（usual 0.6046，virus 0.5616）
- 三种子测试集 Macro-F1：17 → 0.5975，42 → 0.6030，73 → 0.6020；均值 0.6009，标准差 0.0024
- 与 BERT R-Drop 对比：BERT 测试 Macro-F1 0.7284（高 12.54 个百分点），参数量约为 TextCNN 的 25.4 倍，单条推理耗时约为其 266 倍

## 下游舆情敏感性分析结果

- 12,000 条 Weibo-COV 两模型标签一致率：70.91%
- 周度六类情绪结构相关系数：均值 0.9865（中位 0.9912，最小 0.9433）
- 主导情绪一致：47/55 周（85.45%）
- 负面情绪占比相关：Pearson 0.755，Spearman 0.659；平均差 +1.72 个百分点，最大单周差 12.32 个百分点
- 结论：周度情绪结构与宏观趋势对模型选择稳健；负面占比绝对水平与阈值相关结论对模型选择较敏感，正式统计与预警应以 BERT R-Drop 为准

## 使用方式

```python
from model_train.model_infer_api import TextCNNPredictor
predictor = TextCNNPredictor("模型/baseline_textcnn_d/s42/save_model/baseline_best.pth")
predictor.predict(["今天解封了，太开心了"])
```

- `model_infer_api.py` 默认模型为 `bert`；调用 TextCNN 使用 `model_name="textcnn"`（指向本包对应的新模型）或显式传入 checkpoint 路径。
- 重新生成评估：`python model_train/eval_textcnn_d.py`
- 重新生成敏感性分析：`python model_train/sensitivity_analysis.py <WeiboAnalysis仓库路径>`
- 重新生成报告：`python model_train/build_textcnn_d_report.py`、`python model_train/build_compare_report.py`（注：脚本内路径按原工作区相对路径编写，移动目录后需按实际位置调整）
