# 第一步：原始数据核验

## SMP2020 六分类数据

使用自带划分，测试部分选真实评测集。空白和重复均按去除首尾空白后的正文计算。重复数为同一文件内多出的行数。

| 场景 | 划分 | 条数 | 空正文 | 重复非空正文 | 标签计数 |
|---|---|---:|---:|---:|---|
| usual | train | 27768 | 2 | 759 | angry 8344，fear 1220，happy 5379，neutral 5749，sad 4990，surprise 2086 |
| virus | train | 8606 | 0 | 877 | angry 1322，fear 555，happy 4423，neutral 1460，sad 649，surprise 197 |
| usual | val | 2000 | 0 | 8 | angry 586，fear 87，happy 391，neutral 420，sad 346，surprise 170 |
| virus | val | 2000 | 0 | 141 | angry 314，fear 75，happy 923，neutral 476，sad 165，surprise 47 |
| usual | test | 5000 | 0 | 28 | angry 1508，fear 210，happy 1018，neutral 990，sad 900，surprise 374 |
| virus | test | 3000 | 0 | 200 | angry 463，fear 190，happy 1540，neutral 520，sad 219，surprise 68 |

跨划分完全相同的非空正文数（合并两个场景后按不同文本计数）：
- train / val：212
- train / test：439
- val / test：72

## Weibo-COV 本地样本

共 12000 条，空正文 0 条，无法解析的发布时间 0 条。
有效日期从 2019-12-01 到 2020-12-31，覆盖 384 个有记录的日期。
此统计仅针对样本。月度原始记录数与占比另见 weibocov_sampling.csv，月配额按天数比例分配，月内对字段数为 10 的有效记录使用蓄水池随机抽样（种子 42）。

## 交接说明

六分类使用原始英文标签。后续清洗应保留原始正文、来源和划分，并记录每一步删改的条数。
