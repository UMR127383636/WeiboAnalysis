# TextCNN 最新训练版（2026-12-16）

项目正式主模型仍为 BERT R-Drop；TextCNN 为对照模型。

| 目录 | 内容 |
|---|---|
| `model_train/baseline_textcnn_d/` | s17、s42、s73 三个检查点、配置、词表、训练日志及指标 |
| `model_train/baseline/` | s42 兼容路径与训练/预测脚本 |
| `model_train/results_textcnn_d/` | 三种子评估、预测、误差分析、敏感性分析及图表 |
| `model_train/out/member_results/`、`model_train/out/error_analysis/` | s42 最新结果兼容路径 |
| `data/clean/` | 最新过滤 CSV（训练、验证、测试及 Weibo-COV） |
| `data/dict/` | D 版和 V1 停用词表 |
| `data/stats/` | 最新词频与关键词排名 |
| `report/` | 训练与误差分析报告、TextCNN 与 BERT 对比报告 |

旧检查点、输出与旧图表保存在 `model_train/legacy_textcnn/`；此前四组删词实验材料保留为历史记录。

## 推理

```python
from model_train.model_infer_api import predict_texts, batch_predict_dataframe

predict_texts(["今天解封了，太开心了"], model_name="textcnn")
# 读取已按 D 词表过滤的 CSV 时：
# batch_predict_dataframe(df, text_col="tokens_textcnn_d", model_name="textcnn")
# 历史模型：model_name="textcnn_baseline"
```

## 复现

在仓库根目录运行以下命令。依赖见根目录 requirements.txt；仅推理可使用 requirements-inference.txt，并按自己的 CPU/CUDA 安装 PyTorch。

```bash
python -m model_train.baseline.train_baseline --seed 42 --epochs 8 --text-col tokens_textcnn_d --lr 0.002 --label-smoothing 0.1 --weight-decay 0.0001
python -m model_train.eval_textcnn_d
python -m model_train.error_analysis
python -m model_train.sensitivity_analysis .
python -m model_train.build_textcnn_d_report
python -m model_train.build_compare_report
```

重训默认输出至 `model_train/baseline_textcnn_d_retrain/s42/`（由 seed 决定），不会覆盖本次已训练检查点；评估脚本读取交付的三种子检查点。如需评估重训权重，使用 `predict_baseline --checkpoint` 指定相应路径。报告构建依赖 python-docx。

## 主模型结果

测试集 8000 条，seed=42：Accuracy 0.6735、整体 Macro-F1 0.6030、Usual Macro-F1 0.6046、Virus Macro-F1 0.5616。Usual/Virus 等权 Mean F1 为 0.5831。三种子整体 Macro-F1 分别约为 0.5975、0.6030、0.6020。旧版整体 Macro-F1 0.6607；最新版使用 D 版输入词序列，并非以测试分数提升为替换条件。BERT 正式模型不变。
