# wisconsin 四环辅助实验

节点 251，无向非自环边 450，无弦四环 359。有四环的节点 120，按度数和四环数精确分组后可交换分散度的节点 29。

按真实分散度模型在划分 0–2 的验证准确率均值选上限，平局依次优先 0.2、0.1、0.4。三个候选的验证均值为 0.2 → 85.00%、0.1 → 85.00%、0.4 → 85.00%。入选值为 0.2。各结构组采用同一入选值。

所有主结果使用相同十个固定划分，在验证集选出的检查点上评估测试集。表中为百分数的均值 ± 样本标准差。

| 组别 | 上限 | 排列偏移 | Accuracy | Macro-F1 | 分划分记录 |
|---|---:|---:|---:|---:|---|
| base | — | — | 86.08 ± 5.43 | 71.95 ± 11.67 | [JSON](final_base_0.2_0.json) |
| count | 0.2 | — | 82.75 ± 6.90 | 63.50 ± 13.03 | [JSON](final_count_0.2_0.json) |
| orbit | 0.2 | — | 83.92 ± 5.13 | 63.02 ± 10.38 | [JSON](final_orbit_0.2_0.json) |
| shuffle | 0.2 | 0 | 83.92 ± 6.12 | 64.09 ± 11.63 | [JSON](final_shuffle_0.2_0.json) |

同划分差值的单位为百分点。最后一列只统计未用来选上限的划分 3–9。

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | -2.16 | 0/5/5 | -8.93 | -2.80 |
| Count − Baseline | -3.33 | 1/3/6 | -8.46 | -4.48 |
| Orbit − Count | +1.18 | 4/4/2 | -0.47 | +1.68 |
| Orbit − Shuffle | +0.00 | 1/7/2 | -1.06 | +0.00 |
| Shuffle − Baseline | -2.16 | 1/4/5 | -7.87 | -2.80 |

入选上限下的 Shuffle 每次实际改变 10–19 个节点的分散度。真实分散度对一跳权重的直接修正取绝对值后，平均为 0.780 个百分点。

网页文本和超链接取自 [Geom-GCN 数据仓库](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/master/new_data)。

## 主干基线复核

用无辅助主干的划分 0–2 验证集选配置。shared64 → 85.42%、reference32 → 85.83%。入选 reference32。四环上限沿用前面的选择。
- base 的 Accuracy 为 82.94%，Macro-F1 为 63.92%。[逐划分](baseline_check/final_base.json)
- orbit 的 Accuracy 为 84.51%，Macro-F1 为 65.21%。[逐划分](baseline_check/final_orbit.json)
- shuffle 的 Accuracy 为 84.12%，Macro-F1 为 65.96%。[逐划分](baseline_check/final_shuffle.json)

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | +1.57 | 5/1/4 | +1.29 | +1.40 |
| Orbit − Shuffle | +0.39 | 2/6/2 | -0.75 | +0.84 |
| Count − Baseline | +1.76 | 3/5/2 | +4.68 | +0.84 |
| Orbit − Count | -0.20 | 3/1/6 | -3.39 | +0.56 |

同配置 Count 的 Accuracy 为 84.71%，Macro-F1 为 68.60%。[逐划分](baseline_check/final_count.json)
