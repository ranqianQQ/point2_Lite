# chameleon 四环结构辅助实验

10 个固定划分，种子 42–51。按验证集准确率选模，测试集仅在所选检查点上评估。均值 ± 样本标准差。

| 变体 | Accuracy | Macro-F1 | 逐划分记录 |
|---|---:|---:|---|
| Baseline | 47.87 ± 4.04% | 42.89 ± 3.25% | [JSON](chameleon_plainNodefuse_channel/backbone23-19-09.json) |
| C4Count | 48.03 ± 4.03% | 42.41 ± 3.23% | [JSON](chameleon_plainNodefuse_channel_C4Count/backbone23-22-59.json) |
| C4Orbit | 47.19 ± 5.22% | 41.31 ± 3.90% | [JSON](chameleon_plainNodefuse_channel_C4Orbit/backbone23-26-33.json) |
| C4Shuffle | 49.04 ± 4.85% | 42.75 ± 4.84% | [JSON](chameleon_plainNodefuse_channel_C4Shuffle/backbone23-30-20.json) |

下表为同划分差值，单位为百分点。

| 对照 | Accuracy 均差 | 胜/平/负 | Macro-F1 均差 |
|---|---:|---:|---:|
| C4Count − Baseline | +0.17 | 4/1/5 | -0.48 |
| C4Orbit − Baseline | -0.67 | 4/0/6 | -1.58 |
| C4Orbit − C4Count | -0.84 | 4/1/5 | -1.10 |
| C4Orbit − C4Shuffle | -1.85 | 3/0/7 | -1.44 |

全图 890 个节点，无弦四环 63975 个，覆盖 602 个节点。严格按度数和四环数分组后，可交换 96 个节点（10.79%）。10 次随机排列后实际改变的节点比例为 4.27% 至 6.74%。

- C4Count 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 1.3055 个百分点。全部节点与划分中的最大值为 4.0980 个百分点。
- C4Orbit 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 1.3623 个百分点。全部节点与划分中的最大值为 4.4937 个百分点。
- C4Shuffle 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 1.3411 个百分点。全部节点与划分中的最大值为 4.3803 个百分点。
