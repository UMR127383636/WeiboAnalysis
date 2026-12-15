# 清洗交接记录

## 模型组交接

训练、选模、最终评测分别读取 smp_train.csv、smp_val.csv、smp_test.csv。smp_clean_all.csv 仅供汇总。
content_raw 保留原文，content 去除首尾空白并把连续空白合并为空格，保留表情、标点、话题和否定词。label 为六类原标签，split、domain、id 合起来标识来源。
匹配采用清洗后正文完全相等。优先保留官方测试集，然后保留验证集。评测集内部保留原始频次。训练集冲突文本全部隔离，同文同标签只取首次。逐行去向见 smp_removed.csv。

训练集内共有 126 种非空正文对应多个标签（含跨集重合项）。

|划分|原始|保留|移除原因（每行只计一次）|
|---|---:|---:|---|
|train|36374|34038|与验证集重合 214，与测试集重合 1102，训练标签冲突 226，训练同文同标签 792，空正文 2|
|val|4000|3858|与测试集重合 142|
|test|8000|8000|无|

## 舆情组交接

本次输入为data/source/cov_weibo_sample_12000.csv，共 12000 条，保留 12000 条。移除原因：无。
读取 weibocov_clean_time.csv，用 content 推理，用 _id 关联结果，用 created_at 聚合。不同 ID 即使同文也保留，以便统计发文量。月配额按天数比例分配，月内对字段数为 10 的有效记录使用蓄水池随机抽样（种子 42）。

## 复现

安装 requirements.txt 中的预处理依赖后，在交接包根目录运行 python preprocess/preprocess_pipeline.py。
