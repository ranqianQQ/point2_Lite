# chameleon GraphPAE v2

使用 10 个固定划分、种子 42–51。各组使用相同骨干配置和验证准确率选模。

| 变体 | Test Accuracy | Macro-F1 | 逐划分记录 |
|---|---:|---:|---|
| Baseline | 47.87% ± 4.04% | 42.89% ± 3.25% | [JSON](formal/chameleon_plainNodefuse_channel/backbone18-43-12.json) |
| TopoFuse | 41.97% ± 4.58% | 37.68% ± 4.64% | [JSON](formal/chameleon_plainNodefuse_channel_TopoFuse/backbone18-47-36.json) |
| GraphPAE | 42.53% ± 3.90% | 37.92% ± 3.79% | [JSON](formal/chameleon_plainNodefuse_channel_GraphPAE/backbone18-50-41.json) |

配对差值以百分点计。括号为配对 t 描述区间，固定划分可能共享样本。

| 对照 | Accuracy 差值与 95% 区间 | Macro-F1 差值与 95% 区间 | Accuracy 胜/平/负 |
|---|---:|---:|---:|
| TopoFuse − Baseline | -5.90 [-10.27, -1.53] | -5.20 [-9.91, -0.50] | 2/0/8 |
| GraphPAE − TopoFuse | +0.56 [-1.39, +2.51] | +0.24 [-2.05, +2.53] | 5/1/4 |
| GraphPAE − Baseline | -5.34 [-8.27, -2.40] | -4.97 [-8.01, -1.92] | 1/1/8 |

机制检查使用 split 0 的固定扰动。RMSE 以原始谱距离单位计。

- 机制检查 λ=0.01，前十轮梯度比中位数 0.070，初始融合比例 62.5%，符号翻转嵌入最大误差 6e-08，验证最优检查点 RMSE 0.05887，Identity RMSE 0.04442。
- 机制检查 λ=0.0285219，前十轮梯度比中位数 0.240，初始融合比例 62.5%，符号翻转嵌入最大误差 6e-08，验证最优检查点 RMSE 0.05530，Identity RMSE 0.04442。
- 正式 GraphPAE 使用校准值 λ=0.0285219，噪声系数 0.25，Huber β=0.1。
- TopoFuse 的初始融合比例中位数 64.0%，验证最优检查点中位数 64.5%。
- GraphPAE 的初始融合比例中位数 64.0%，验证最优检查点中位数 64.5%。
- 正式 GraphPAE 各划分前十轮梯度比中位数再取中位数为 0.292。验证最优检查点平均 RMSE 0.05378，对照 0.04375，有 0/10 个划分优于 Identity。
