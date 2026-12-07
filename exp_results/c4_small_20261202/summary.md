# 四环辅助模块的小图实验

每格为十个固定划分上的平均测试 Accuracy / Macro-F1（%），两项指标使用同一个按验证准确率选择的检查点。基线是同一主干 plainNodefuse_channel。各组使用相同的数据划分、主干初始化种子和训练配置。各数据集链接内含标准差、逐划分结果、真实分散度和打乱分散度的配对差值。

| 数据集与主干 | 偏置上限 | 基线 | 仅四环数 | 四环数＋真实分散度 | 四环数＋组内打乱分散度 | 真实组相对基线胜/平/负（Accuracy） |
|---|---:|---:|---:|---:|---:|---:|
| [Chameleon · 原配置](chameleon/comparison.md) | 0.1 | 47.87 / 42.89 | 48.09 / 42.28 | 46.63 / 39.95 | 48.71 / 42.53 | 4/0/6 |
| [Cornell · 统一 64 维](cornell/comparison.md) | 0.2 | 73.24 / 54.72 | 71.35 / 52.96 | 73.51 / 56.62 | 72.97 / 53.99 | 3/5/2 |
| [Cornell · 基线验证选定 32 维](cornell/comparison.md) | 0.2 | 74.59 / 59.51 | 75.41 / 58.90 | 73.78 / 54.55 | 73.78 / 54.40 | 2/5/3 |
| [Texas · 统一 64 维](texas/comparison.md) | 0.2 | 81.35 / 53.82 | 81.89 / 54.48 | 80.81 / 54.26 | 81.35 / 54.11 | 1/6/3 |
| [Texas · 基线验证选定 32 维](texas/comparison.md) | 0.2 | 81.08 / 57.31 | 80.54 / 55.64 | 82.16 / 58.34 | 81.35 / 55.90 | 2/6/2 |
| [Wisconsin · 统一 64 维](wisconsin/comparison.md) | 0.2 | 86.08 / 71.95 | 82.75 / 63.50 | 83.92 / 63.02 | 83.92 / 64.09 | 0/5/5 |
| [Wisconsin · 基线验证选定 32 维](wisconsin/comparison.md) | 0.2 | 82.94 / 63.92 | 84.71 / 68.60 | 84.51 / 65.21 | 84.12 / 65.96 | 5/1/4 |
| [Cora · Geom-GCN 划分 64 维](cora/comparison.md) | 0.4 | 85.27 / 84.05 | 85.73 / 84.48 | 85.51 / 84.10 | 85.29 / 83.79 | 4/2/4 |
| [Cora · 历史划分 32 维](cora/comparison.md) | 0.2 | 85.40 / 83.71 | 85.75 / 84.06 | 85.62 / 83.93 | 85.49 / 83.71 | 5/0/5 |

## Chameleon 排列种子复核

固定偏置上限 0.2 和十个模型种子，只改变度数与四环数相同的节点组内分散度的排列。三次使用同一批测试划分。

| 排列种子偏移 | Accuracy | Macro-F1 | 相对基线 Accuracy 差（百分点） |
|---:|---:|---:|---:|
| 0 | 49.04 | 42.75 | +1.18 |
| 1000 | 48.76 | 42.84 | +0.90 |
| 2000 | 48.93 | 42.88 | +1.07 |

## 实验口径

- 三张 WebKB 的节点数依次为 Cornell 183、Texas 183、Wisconsin 251。网页和边表来自 [Geom-GCN 数据仓库](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/master/new_data)，使用本地保存的十个固定划分。
- 先以 64 维配置对各小图做统一实验。WebKB 又用无辅助主干在划分 0–2 的验证准确率比较两套配置。32 维配置还改变了学习率、归一化、dropout 和早停；三张图的验证集均选中它。每个入选配置均重新配对比较四组。两套结果均保留。
- 辅助模块固定在最后一个块的一跳融合分数上。候选偏置上限为 0.1、0.2、0.4，对同组原始分数，一跳权重的直接变化上限分别约为 2.5、5.0、10.0 个百分点。正式组使用同一入选值。在原配置或统一 64 维配置下用前三个划分的平均验证准确率选上限，WebKB 32 维组沿用该值。各单图报告也列出了余下七个划分的差值。
- Cora 共 2,708 个节点。Geom-GCN 十划分覆盖最大连通分量的 2,485 个节点。本地完整 IGNN 项目使用另一组全图固定划分。复核中对齐其十个划分哈希、32 维配置和种子，固定辅助上限 0.2。历史 plain 同种子组 Accuracy 为 85.80%，同配置重新训练的 plainNodefuse_channel 为 85.40%。[历史原始记录摘录](cora_reference.json)
- Chameleon 的默认上限复用已核对划分和配置的旧记录。三张 WebKB 使用 CPU。Chameleon 和 Cora 的正式结果使用 CUDA，Cora 中途停止的 CPU 预跑记录保存在 cora_cpu_partial，未计入统计。

## 复现

在仓库根目录运行。脚本从分划分 JSON 续跑并重生成报告。

```powershell
$env:MKL_THREADING_LAYER='SEQUENTIAL'
python exp_results/c4_small_20261202/run.py chameleon cora --device cuda:0
python exp_results/c4_small_20261202/run.py cornell texas wisconsin --device cpu
python exp_results/c4_small_20261202/baseline_check.py cornell texas wisconsin --device cpu
python exp_results/c4_small_20261202/baseline_check.py cora --device cuda:0
python exp_results/c4_small_20261202/report.py chameleon cornell texas wisconsin cora
```
