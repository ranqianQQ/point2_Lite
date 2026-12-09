# Actor 与 Chameleon 的 28 种轨道融合实验

两图采用同一套输入与训练规则。28 种轨道全部保留，不按数据集或测试排名筛选。本地 Actor 有 7,600 个节点，filtered Chameleon 有 890 个节点。

## IGNN 端到端类别分数融合

每个固定划分用训练集内部五折生成 5 个类别的折外 SVM 分数。验证和测试节点用五个模型的均值。标准化后用零初始化的 5×5 矩阵映射到 IGNN 分类分数并相加，随 IGNN 联合训练。基线直接复用种子 42–51 的 10 条记录。关闭分数指在同一个训练完成的检查点移除结构贡献。

|图|基线 Acc|融合 Acc|ΔAcc|胜/平/负|基线 F1|融合 F1|ΔF1|关闭分数 Acc|预测改变率|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
|[Actor](actor/stack.json)|37.89 ± 1.52|37.67 ± 1.17|-0.22|3/0/7|34.94 ± 1.83|34.84 ± 1.30|-0.10|37.78|2.84|
|[Chameleon](chameleon/stack.json)|47.87 ± 4.04|47.81 ± 3.77|-0.06|3/2/5|42.89 ± 3.25|41.33 ± 4.53|-1.55|47.02|11.80|

### 同一检查点的结构贡献

在已训练的融合模型中，分别保留和关闭结构分数。其差值衡量当前模型对结构的依赖，无法替代原主干对照。两图共用相同训练规则，各自学习参数。折外训练中若线性 SVM 达到迭代上限，从当前解继续以 L-BFGS-B 优化相同的带类别权重、L2 正则和平方铰链损失的目标。

|图|保留分数 ΔAcc|保留分数 ΔF1|ΔAcc 胜/平/负|
|---|---:|---:|---:|
|Actor|-0.11|-0.13|3/2/5|
|Chameleon|+0.79|+1.26|6/0/4|

## 冻结表示对照

H 来自验证选中的缓存隐藏表示。用同一个岭分类器比较 H、拼接 [H,S]、交互 [H,H⊗S]、同度打乱 S 后的交互。H 和 S 按训练列标准化并各除以维数的平方根，岭惩罚为 0.01 × 训练节点数。交互项借助两个 Gram 矩阵的逐元素积计算。冻结探针使用新分类器，分数只在本表内比较。

|图|读出|Acc|ΔAcc|Macro-F1|ΔF1|宏 AUC|ΔAUC|
|---|---|---:|---:|---:|---:|---:|---:|
|[Actor](actor/fusion.json)|H|36.77|+0.00|34.40|+0.00|70.11|+0.00|
|[Actor](actor/fusion.json)|concat|36.66|-0.11|34.21|-0.19|69.96|-0.16|
|[Actor](actor/fusion.json)|interaction|36.84|+0.07|34.36|-0.05|70.08|-0.03|
|[Actor](actor/fusion.json)|shuffle|36.70|-0.07|34.19|-0.21|70.04|-0.07|
|[Chameleon](chameleon/fusion.json)|H|45.84|+0.00|40.90|+0.00|74.70|+0.00|
|[Chameleon](chameleon/fusion.json)|concat|45.96|+0.11|41.10|+0.19|74.23|-0.47|
|[Chameleon](chameleon/fusion.json)|interaction|45.11|-0.73|39.93|-0.97|74.91|+0.21|
|[Chameleon](chameleon/fusion.json)|shuffle|45.51|-0.34|40.45|-0.45|74.66|-0.04|

## 逐类结构分类与跨图比较

[Actor 完整排名](actor/rankings.md) · [Chameleon 完整排名](chameleon/rankings.md) · [两图 28 种轨道补充效果](common.md)

|图|协议|按测试事后取每类最大 AUC 的平均值|验证选优测试宏 AUC|全 28 种宏 AUC|
|---|---|---:|---:|---:|
|Actor|作者流程 · 每类分层 80/20|51.20|—|50.43|
|Actor|项目固定划分 · 作者式嵌入|51.26|49.79|49.97|
|Actor|项目固定划分 · 旧嵌入|51.07|50.34|49.79|
|Chameleon|作者流程 · 每类分层 80/20|65.79|—|67.67|
|Chameleon|项目固定划分 · 作者式嵌入|64.99|62.60|66.15|
|Chameleon|项目固定划分 · 旧嵌入|65.65|62.62|66.37|

## 方法及复现

每轨道 5 维，组合共 140 维。复用本地无向轨道计数，参考[论文](https://www.nature.com/articles/s41598-026-44410-x)和[作者分类脚本](https://github.com/samwindels/gradco_analysis/blob/main/src/train_ovr_per_class.py)，每类独立训练带类别平衡的 LinearSVC，C=1。作者流程对全图无标签特征标准化，按二值标签分层随机划分 10 次，测试占 20%。固定划分为仓库的 48/32/20，标准化只拟合训练节点。两组数据版本及随机数实现与作者环境可能不同。

作者式嵌入按[其 OPMI 实现](https://github.com/samwindels/gradco_analysis/blob/main/src/orbit_ppmi.py)先对每个矩阵加单位阵，再计算正 OPMI，按[其截断 SVD 流程](https://github.com/samwindels/gradco_analysis/blob/main/src/compute_svd.py)取前 5 列。本次使用稀疏计算并固定 SVD 种子 42。旧嵌入直接取原缓存，无单位阵，直接做 5 维随机 SVD。类别编号为 0–4。测试 AUC 排名是事后描述，不能作为无偏选优性能。

下列命令在仓库根目录执行，依赖本地轨道矩阵和已缓存的 IGNN 表示。

```powershell
python -B orbit_probe.py --ovr --datasets actor chameleon
python -B orbit_stack.py --datasets actor chameleon
python -B orbit_ovr_report.py
```
