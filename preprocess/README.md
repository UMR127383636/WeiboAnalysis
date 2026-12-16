# 环境与复现

## 更新已有的 Weibo-COV 预测表

在已安装看板依赖的环境中，从仓库根目录运行 `python preprocess/update_weibocov_tokens.py`。脚本读取已有预测表的 `content`，使用当前主题词表更新 `tokens_filtered`，无需原始数据或 `data/clean`。看板另读分析分词，更新共用词表后还需重建统计，见[舆情系统使用说明](../docs/使用说明_舆情组.md)。

## 从原始文件重跑基础预处理

重跑前先准备好本地的 `data/source` 和 `data/raw`，再从仓库根目录执行以下命令。已有的 CSV、统计图和 Notebook 输出可以直接查看。基础流水线在 Python 3.12 环境运行，依赖见根目录 requirements.txt。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python preprocess/audit_inputs.py
.\.venv\Scripts\python preprocess/preprocess_pipeline.py
.\.venv\Scripts\python preprocess/ewect_distribution.py
.\.venv\Scripts\python preprocess/weibocov_time_coverage.py
.\.venv\Scripts\python preprocess/weibocov_sampling.py
.\.venv\Scripts\python preprocess/delivery_report.py
```

主程序保留原文、隔离训练标签冲突、沿用官方划分，并为两套数据生成一致的分词列。主程序写入 data/raw、data/clean 和清洗记录；统计与绘图脚本另写入 data/stats 和 report/figures。月度分布脚本会流式读取全部 13 个原始月表，日常使用小样本时可跳过。

如果调整 data/dict/stopwords.txt，可运行 prepare_ewect.py 刷新 EWECT 总表及三个划分，再用 --dataset cov 刷新时间样本。两个数据集使用同一份词表，以保持训练与推理输入一致。

## 分词、过滤与依存句法的关系

课程要求列出了三项处理，未指定 CSV 必须保存哪些中间列。两列词序列是本项目的交接设计，具体模型的选列规则见[数据说明](../data/README.md)。

当前实现有两条数据路径：

- **词级特征（全部清洗记录）**：清洗正文 → jieba 分词 → 保存 tokens → 按停用词表过滤 → 保存 tokens_filtered。
- **依存句法（三条 EWECT 训练样例）**：读取同一份清洗正文 content → LTP 自行分词（cws）→ 预测依存关系（dep）。保留“的、地、得”等功能词，可以分析它们与句中其他词的关系。各依存弧的词编号对应 LTP 自己的分词序列。

主程序可以顺序执行两项工作，但 LTP 的实际输入是完整正文。如果验收要求是“把停用词过滤后的序列直接传入 LTP”或“为每一行生成依存关系”，当前实现与该口径有差异。仅保存 tokens 和 tokens_filtered 不能证明已执行句法分析；实际输出见[依存关系样例](../data/stats/ltp_examples.md)。

句法分析使用 LTP/tiny。首次下载需要联网；已有本地模型时将下面的模型名替换为模型目录。

```powershell
.\.venv\Scripts\python preprocess/ltp_syntax_analysis.py --model LTP/tiny
```

也可向主流水线传入 --ltp-model 和本地模型目录一次生成句法样例。核对数据字段可打开 [Notebook](preprocess_demo.ipynb) 后从首个单元顺序运行。运行后核对 EWECT 三个划分分别为 34,038、3,858、8,000 条，Weibo-COV 样本为 12,000 个不同微博 ID。
