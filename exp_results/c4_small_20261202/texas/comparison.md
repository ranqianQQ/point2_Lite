# texas 四环辅助实验

节点 183，无向非自环边 279，无弦四环 59。有四环的节点 59，按度数和四环数精确分组后可交换分散度的节点 7。

按真实分散度模型在划分 0–2 的验证准确率均值选上限，平局依次优先 0.2、0.1、0.4。三个候选的验证均值为 0.2 → 87.57%、0.1 → 87.57%、0.4 → 87.01%。入选值为 0.2。各结构组采用同一入选值。

所有主结果使用相同十个固定划分，在验证集选出的检查点上评估测试集。表中为百分数的均值 ± 样本标准差。

| 组别 | 上限 | 排列偏移 | Accuracy | Macro-F1 | 分划分记录 |
|---|---:|---:|---:|---:|---|
| base | — | — | 81.35 ± 6.04 | 53.82 ± 10.13 | [JSON](final_base_0.2_0.json) |
| count | 0.2 | — | 81.89 ± 5.56 | 54.48 ± 8.66 | [JSON](final_count_0.2_0.json) |
| orbit | 0.2 | — | 80.81 ± 5.47 | 54.26 ± 9.15 | [JSON](final_orbit_0.2_0.json) |
| shuffle | 0.2 | 0 | 81.35 ± 5.62 | 54.11 ± 9.38 | [JSON](final_shuffle_0.2_0.json) |

同划分差值的单位为百分点。最后一列只统计未用来选上限的划分 3–9。

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | -0.54 | 1/6/3 | +0.44 | -0.77 |
| Count − Baseline | +0.54 | 2/6/2 | +0.66 | +0.77 |
| Orbit − Count | -1.08 | 2/4/4 | -0.22 | -1.54 |
| Orbit − Shuffle | -0.54 | 1/6/3 | +0.16 | -0.77 |
| Shuffle − Baseline | +0.00 | 2/7/1 | +0.29 | +0.00 |

入选上限下的 Shuffle 每次实际改变 2–7 个节点的分散度。真实分散度对一跳权重的直接修正取绝对值后，平均为 0.398 个百分点。

网页文本和超链接取自 [Geom-GCN 数据仓库](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/master/new_data)。

## 主干基线复核

用无辅助主干的划分 0–2 验证集选配置。shared64 → 87.01%、reference32 → 89.27%。入选 reference32。四环上限沿用前面的选择。
- base 的 Accuracy 为 81.08%，Macro-F1 为 57.31%。[逐划分](baseline_check/final_base.json)
- orbit 的 Accuracy 为 82.16%，Macro-F1 为 58.34%。[逐划分](baseline_check/final_orbit.json)
- shuffle 的 Accuracy 为 81.35%，Macro-F1 为 55.90%。[逐划分](baseline_check/final_shuffle.json)

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | +1.08 | 2/6/2 | +1.03 | +1.93 |
| Orbit − Shuffle | +0.81 | 3/5/2 | +2.44 | +1.54 |
| Count − Baseline | -0.54 | 3/3/4 | -1.67 | -0.39 |
| Orbit − Count | +1.62 | 5/2/3 | +2.71 | +2.32 |

同配置 Count 的 Accuracy 为 80.54%，Macro-F1 为 55.64%。[逐划分](baseline_check/final_count.json)
