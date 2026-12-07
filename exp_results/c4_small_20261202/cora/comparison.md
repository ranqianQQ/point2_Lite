# cora 四环辅助实验

节点 2708，无向非自环边 5278，无弦四环 1536。有四环的节点 1125，按度数和四环数精确分组后可交换分散度的节点 593。

按真实分散度模型在划分 0–2 的验证准确率均值选上限，平局依次优先 0.2、0.1、0.4。三个候选的验证均值为 0.2 → 86.81%、0.1 → 86.77%、0.4 → 86.85%。入选值为 0.4。各结构组采用同一入选值。

所有主结果使用相同十个固定划分，在验证集选出的检查点上评估测试集。表中为百分数的均值 ± 样本标准差。

| 组别 | 上限 | 排列偏移 | Accuracy | Macro-F1 | 分划分记录 |
|---|---:|---:|---:|---:|---|
| base | — | — | 85.27 ± 1.48 | 84.05 ± 1.71 | [JSON](final_base_0.2_0.json) |
| count | 0.4 | — | 85.73 ± 1.23 | 84.48 ± 1.36 | [JSON](final_count_0.4_0.json) |
| orbit | 0.2 | — | 85.33 ± 1.41 | 84.00 ± 1.55 | [JSON](final_orbit_0.2_0.json) |
| orbit | 0.4 | — | 85.51 ± 1.08 | 84.10 ± 1.31 | [JSON](final_orbit_0.4_0.json) |
| shuffle | 0.4 | 0 | 85.29 ± 1.50 | 83.79 ± 1.60 | [JSON](final_shuffle_0.4_0.json) |

同划分差值的单位为百分点。最后一列只统计未用来选上限的划分 3–9。

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | +0.24 | 4/2/4 | +0.05 | +0.17 |
| Count − Baseline | +0.46 | 5/2/3 | +0.43 | +0.26 |
| Orbit − Count | -0.22 | 2/3/5 | -0.38 | -0.09 |
| Orbit − Shuffle | +0.22 | 6/3/1 | +0.31 | +0.32 |
| Shuffle − Baseline | +0.02 | 4/1/5 | -0.26 | -0.14 |
| Orbit 入选上限 − 默认上限 | +0.18 | 3/2/5 | +0.09 | +0.09 |

入选上限下的 Shuffle 每次实际改变 293–327 个节点的分散度。真实分散度对一跳权重的直接修正取绝对值后，平均为 0.731 个百分点。

Cora 在 2,708 个节点上计算结构，十个固定划分的掩码均恰好覆盖最大连通分量的 2,485 个节点。

## 主干基线复核

沿用本地完整项目的 32 维配置与历史十划分，逐一核对划分哈希。历史 plain 同种子组均值为 85.80%。本次直接对照为重跑的 plainNodefuse_channel，C4 上限固定 0.2。
- base 的 Accuracy 为 85.40%，Macro-F1 为 83.71%。[逐划分](baseline_check/final_base.json)
- orbit 的 Accuracy 为 85.62%，Macro-F1 为 83.93%。[逐划分](baseline_check/final_orbit.json)
- shuffle 的 Accuracy 为 85.49%，Macro-F1 为 83.71%。[逐划分](baseline_check/final_shuffle.json)

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | +0.22 | 5/0/5 | +0.21 | +0.24 |
| Orbit − Shuffle | +0.13 | 7/0/3 | +0.22 | +0.53 |
| Count − Baseline | +0.35 | 6/0/4 | +0.34 | +0.29 |
| Orbit − Count | -0.13 | 5/0/5 | -0.13 | -0.05 |

同配置 Count 的 Accuracy 为 85.75%，Macro-F1 为 84.06%。[逐划分](baseline_check/final_count.json)
