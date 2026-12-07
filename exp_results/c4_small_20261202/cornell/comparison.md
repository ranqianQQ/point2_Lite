# cornell 四环辅助实验

节点 183，无向非自环边 277，无弦四环 55。有四环的节点 54，按度数和四环数精确分组后可交换分散度的节点 9。

按真实分散度模型在划分 0–2 的验证准确率均值选上限，平局依次优先 0.2、0.1、0.4。三个候选的验证均值为 0.2 → 77.40%、0.1 → 76.84%、0.4 → 76.84%。入选值为 0.2。各结构组采用同一入选值。

所有主结果使用相同十个固定划分，在验证集选出的检查点上评估测试集。表中为百分数的均值 ± 样本标准差。

| 组别 | 上限 | 排列偏移 | Accuracy | Macro-F1 | 分划分记录 |
|---|---:|---:|---:|---:|---|
| base | — | — | 73.24 ± 4.84 | 54.72 ± 8.51 | [JSON](final_base_0.2_0.json) |
| count | 0.2 | — | 71.35 ± 4.26 | 52.96 ± 7.89 | [JSON](final_count_0.2_0.json) |
| orbit | 0.2 | — | 73.51 ± 4.90 | 56.62 ± 8.23 | [JSON](final_orbit_0.2_0.json) |
| shuffle | 0.2 | 0 | 72.97 ± 4.59 | 53.99 ± 8.10 | [JSON](final_shuffle_0.2_0.json) |

同划分差值的单位为百分点。最后一列只统计未用来选上限的划分 3–9。

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | +0.27 | 3/5/2 | +1.89 | +0.00 |
| Count − Baseline | -1.89 | 0/6/4 | -1.76 | -1.93 |
| Orbit − Count | +2.16 | 5/4/1 | +3.65 | +1.93 |
| Orbit − Shuffle | +0.54 | 2/8/0 | +2.63 | +0.39 |
| Shuffle − Baseline | -0.27 | 2/5/3 | -0.73 | -0.39 |

入选上限下的 Shuffle 每次实际改变 2–6 个节点的分散度。真实分散度对一跳权重的直接修正取绝对值后，平均为 0.370 个百分点。

网页文本和超链接取自 [Geom-GCN 数据仓库](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/master/new_data)。

## 主干基线复核

用无辅助主干的划分 0–2 验证集选配置。shared64 → 77.40%、reference32 → 80.79%。入选 reference32。四环上限沿用前面的选择。
- base 的 Accuracy 为 74.59%，Macro-F1 为 59.51%。[逐划分](baseline_check/final_base.json)
- orbit 的 Accuracy 为 73.78%，Macro-F1 为 54.55%。[逐划分](baseline_check/final_orbit.json)
- shuffle 的 Accuracy 为 73.78%，Macro-F1 为 54.40%。[逐划分](baseline_check/final_shuffle.json)

| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |
|---|---:|---:|---:|---:|
| Orbit − Baseline | -0.81 | 2/5/3 | -4.96 | +0.77 |
| Orbit − Shuffle | +0.00 | 5/2/3 | +0.15 | +1.16 |
| Count − Baseline | +0.81 | 4/2/4 | -0.61 | +0.77 |
| Orbit − Count | -1.62 | 3/1/6 | -4.35 | +0.00 |

同配置 Count 的 Accuracy 为 75.41%，Macro-F1 为 58.90%。[逐划分](baseline_check/final_count.json)
