# actor GraphPAE v2

使用 10 个固定划分、种子 42–51。各组使用相同骨干配置和验证准确率选模。

| 变体 | Test Accuracy | Macro-F1 | 逐划分记录 |
|---|---:|---:|---|
| Baseline | 37.89% ± 1.52% | 34.94% ± 1.83% | [JSON](formal/actor_plainNodefuse_channel/backbone18-54-45.json) |
| TopoFuse | 37.76% ± 1.34% | 34.62% ± 1.53% | [JSON](formal/actor_plainNodefuse_channel_TopoFuse/backbone18-56-39.json) |
| GraphPAE | 37.94% ± 1.29% | 35.24% ± 1.30% | [JSON](formal/actor_plainNodefuse_channel_GraphPAE/backbone18-59-20.json) |

配对差值以百分点计。括号为配对 t 描述区间，固定划分可能共享样本。

| 对照 | Accuracy 差值与 95% 区间 | Macro-F1 差值与 95% 区间 | Accuracy 胜/平/负 |
|---|---:|---:|---:|
| TopoFuse − Baseline | -0.13 [-0.68, +0.42] | -0.31 [-1.56, +0.94] | 4/2/4 |
| GraphPAE − TopoFuse | +0.18 [-0.14, +0.51] | +0.61 [-0.55, +1.78] | 7/0/3 |
| GraphPAE − Baseline | +0.05 [-0.29, +0.40] | +0.30 [-0.23, +0.82] | 7/0/3 |

机制检查使用 split 0 的固定扰动。RMSE 以原始谱距离单位计。

- 机制检查 λ=0.01，前十轮梯度比中位数 0.086，初始融合比例 5.3%，符号翻转嵌入最大误差 1.2e-07，验证最优检查点 RMSE 0.03094，Identity RMSE 0.01103。
- 机制检查 λ=0.0233554，前十轮梯度比中位数 0.206，初始融合比例 5.3%，符号翻转嵌入最大误差 1.2e-07，验证最优检查点 RMSE 0.03156，Identity RMSE 0.01103。
- 正式 GraphPAE 使用校准值 λ=0.0233554，噪声系数 0.25，Huber β=0.1。
- TopoFuse 的初始融合比例中位数 5.4%，验证最优检查点中位数 8.5%。
- GraphPAE 的初始融合比例中位数 5.4%，验证最优检查点中位数 8.3%。
- 正式 GraphPAE 各划分前十轮梯度比中位数再取中位数为 0.487。验证最优检查点平均 RMSE 0.03273，对照 0.01097，有 0/10 个划分优于 Identity。
