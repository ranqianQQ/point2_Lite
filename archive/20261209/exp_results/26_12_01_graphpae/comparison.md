# GraphPAE 拓扑位置重构对照

使用本地骨干配置和 CUDA。每组使用 10 个固定划分、种子 42–51，训练上限 2000 轮并沿用数据集原有的验证集早停。测试指标来自验证准确率选出的权重。

| 数据集 | 组别 | Test Accuracy | Macro-F1 | 逐划分 JSON |
|---|---|---:|---:|---|
| chameleon | Baseline | 47.87% ± 4.04% | 42.89% ± 3.25% | [10 splits](chameleon_plainNodefuse_channel/backbone16-56-51.json) |
| chameleon | TopoFuse | 40.51% ± 3.33% | 37.00% ± 2.92% | [10 splits](chameleon_plainNodefuse_channel_TopoFuse/backbone17-01-23.json) |
| chameleon | GraphPAE | 40.79% ± 2.23% | 37.15% ± 2.30% | [10 splits](chameleon_plainNodefuse_channel_GraphPAE/backbone17-05-17.json) |
| actor | Baseline | 37.89% ± 1.52% | 34.94% ± 1.83% | [10 splits](actor_plainNodefuse_channel/backbone17-09-25.json) |
| actor | TopoFuse | 38.07% ± 1.29% | 35.38% ± 1.40% | [10 splits](actor_plainNodefuse_channel_TopoFuse/backbone17-11-53.json) |
| actor | GraphPAE | 37.97% ± 1.32% | 35.23% ± 1.41% | [10 splits](actor_plainNodefuse_channel_GraphPAE/backbone17-15-20.json) |
| squirrel | Baseline | 43.10% ± 2.54% | 35.35% ± 4.01% | [10 splits](squirrel_plainNodefuse_channel/backbone17-19-00.json) |
| squirrel | TopoFuse | 43.30% ± 1.29% | 36.58% ± 1.82% | [10 splits](squirrel_plainNodefuse_channel_TopoFuse/backbone17-23-11.json) |
| squirrel | GraphPAE | 43.44% ± 2.34% | 35.67% ± 2.36% | [10 splits](squirrel_plainNodefuse_channel_GraphPAE/backbone17-29-20.json) |

配对差值以百分点计，括号内为配对 t 95% 区间。不同固定划分可能共享样本，区间仅作本轮描述。

| 数据集 | 对比 | Accuracy 差值（95% 区间） | Macro-F1 差值（95% 区间） | Accuracy 胜 / 平 / 负 |
|---|---|---:|---:|---:|
| chameleon | TopoFuse − Baseline | -7.36 [-9.37, -5.35] | -5.88 [-8.02, -3.75] | 0 / 0 / 10 |
| chameleon | GraphPAE − TopoFuse | +0.28 [-1.93, +2.49] | +0.14 [-2.23, +2.52] | 5 / 1 / 4 |
| chameleon | GraphPAE − Baseline | -7.08 [-9.77, -4.39] | -5.74 [-8.18, -3.31] | 0 / 1 / 9 |
| actor | TopoFuse − Baseline | +0.18 [-0.39, +0.74] | +0.44 [-0.33, +1.21] | 4 / 0 / 6 |
| actor | GraphPAE − TopoFuse | -0.09 [-0.32, +0.14] | -0.14 [-0.46, +0.17] | 3 / 1 / 6 |
| actor | GraphPAE − Baseline | +0.09 [-0.52, +0.69] | +0.30 [-0.64, +1.23] | 4 / 0 / 6 |
| squirrel | TopoFuse − Baseline | +0.20 [-1.56, +1.97] | +1.23 [-2.19, +4.65] | 4 / 0 / 6 |
| squirrel | GraphPAE − TopoFuse | +0.13 [-1.01, +1.28] | -0.91 [-2.22, +0.40] | 5 / 1 / 4 |
| squirrel | GraphPAE − Baseline | +0.34 [-1.90, +2.57] | +0.32 [-2.83, +3.48] | 6 / 0 / 4 |

逐划分验证与位置损失：

- chameleon 的 GraphPAE 全程平均位置损失（先按 split 求均值）为 0.00179，位置损失权重 0.01。
- actor 的 GraphPAE 全程平均位置损失（先按 split 求均值）为 0.00254，位置损失权重 0.01。
- squirrel 的 GraphPAE 全程平均位置损失（先按 split 求均值）为 0.00226，位置损失权重 0.001。
