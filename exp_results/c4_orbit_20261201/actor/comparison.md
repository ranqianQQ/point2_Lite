# actor 四环结构辅助实验

10 个固定划分，种子 42–51。按验证集准确率选模，测试集仅在所选检查点上评估。均值 ± 样本标准差。

| 变体 | Accuracy | Macro-F1 | 逐划分记录 |
|---|---:|---:|---|
| Baseline | 37.89 ± 1.52% | 34.94 ± 1.83% | [JSON](actor_plainNodefuse_channel/backbone23-33-43.json) |
| C4Count | 37.80 ± 1.22% | 34.95 ± 1.36% | [JSON](actor_plainNodefuse_channel_C4Count/backbone23-35-44.json) |
| C4Orbit | 37.88 ± 1.15% | 35.12 ± 1.35% | [JSON](actor_plainNodefuse_channel_C4Orbit/backbone23-37-44.json) |
| C4Shuffle | 37.87 ± 1.24% | 35.13 ± 1.41% | [JSON](actor_plainNodefuse_channel_C4Shuffle/backbone23-39-38.json) |

下表为同划分差值，单位为百分点。

| 对照 | Accuracy 均差 | 胜/平/负 | Macro-F1 均差 |
|---|---:|---:|---:|
| C4Count − Baseline | -0.09 | 4/0/6 | +0.01 |
| C4Orbit − Baseline | -0.01 | 4/1/5 | +0.19 |
| C4Orbit − C4Count | +0.09 | 8/1/1 | +0.17 |
| C4Orbit − C4Shuffle | +0.01 | 5/1/4 | -0.00 |

全图 7600 个节点，无弦四环 47606 个，覆盖 4065 个节点。严格按度数和四环数分组后，可交换 2177 个节点（28.64%）。10 次随机排列后实际改变的节点比例为 12.24% 至 13.03%。

- C4Count 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 0.1106 个百分点。全部节点与划分中的最大值为 1.0474 个百分点。
- C4Orbit 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 0.1524 个百分点。全部节点与划分中的最大值为 1.1529 个百分点。
- C4Shuffle 在验证所选检查点对一跳权重的直接影响，取绝对值后按节点和划分平均为 0.1515 个百分点。全部节点与划分中的最大值为 1.1509 个百分点。
