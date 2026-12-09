"""Generate the per-graph rankings and shared-rule comparison without retraining."""
import numpy as np

from orbit_baseline import read, load_baseline
from orbit_ovr import DATASETS, RESULTS, relation_names

PROTOCOLS = {"paper80": "作者流程 · 每类分层 80/20", "fixed": "项目固定划分 · 作者式嵌入",
             "fixed_original": "项目固定划分 · 旧嵌入"}


def fmt(values):
    return f"{100*np.mean(values):.2f} ± {100*np.std(values, ddof=1):.2f}"


def win(d):
    return f"{sum(d>0)}/{sum(d==0)}/{sum(d<0)}"


def rank_report(name):
    dest = RESULTS / name
    lines = [f"# {name.title()} 逐类别轨道 AUC 排名", "",
             "类别使用本地原始编号。每项为 10 次 One-vs-Rest 线性 SVM 的测试 ROC-AUC 均值和样本标准差，单位为 %。"
             "排名按平均测试 AUC 列出，仅用于描述。固定划分的验证选优每次只按本次验证集选一个轨道，再报告对应测试 AUC。"
             "全部 28 种组合单独训练，未包含在单轨道排名中。", ""]
    for key, title in PROTOCOLS.items():
        r = read(dest/(key + ".json"))
        lines += [f"## {title}", "", f"[逐次分数与划分摘要]({key}.json)", "",
                  "|类别|正例数|事后第 1 名|事后第 1 名 AUC|验证选优测试 AUC|全部 28 种 AUC|",
                  "|---|---:|---|---:|---:|---:|"]
        for c, item in r.items():
            scores, best = item["scores"], item["ranking"][0]
            val = fmt(item["validation_choice"]["test"]) if "validation_choice" in item else "—"
            lines.append(f'|{c}|{item["positives"]}|{best}|{fmt(scores[best]["test"])}|{val}|{fmt(scores["all"]["test"])}|')
        lines += ["", "|名次|类别 0|类别 1|类别 2|类别 3|类别 4|", "|---:|---|---|---|---|---|"]
        for i in range(28):
            cells = [str(i+1)]
            for item in r.values():
                orbit = item["ranking"][i]
                cells.append(orbit+" · "+fmt(item["scores"][orbit]["test"]))
            lines.append("|" + "|".join(cells) + "|")
        lines.append("")
    (dest/"rankings.md").write_text("\n".join(lines), encoding="utf8")


def arr(rows, model, split, metric):
    return np.array([(r[model] if model in r else r["single"][model])[split][metric] for r in rows])


def delta(rows, model, metric="auc", split="test"):
    a = arr(rows, model, split, metric)-arr(rows, "H", split, metric)
    return 100*(a.mean(1) if a.ndim == 2 else a)


def joint_report():
    groups = {name: read(RESULTS/name/"fusion.json") for name in DATASETS}
    keys = relation_names("actor")
    lines = ["# 同一种轨道对两张图的补充价值", "",
             "每行将同一种轨道与冻结表示 H 做乘性交互，和仅使用 H 的同配置岭分类器配对。"
             "按两图验证宏 AUC 增益的较小值降序展示。所有变化为百分点，胜平负按各划分的测试宏 AUC 统计。"
             "这张表用于分析，不用于选取主方案的输入。", "",
             "|轨道|Actor 验证 ΔAUC|测试 ΔAUC|胜/平/负|ΔAcc|ΔF1|Chameleon 验证 ΔAUC|测试 ΔAUC|胜/平/负|ΔAcc|ΔF1|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def criterion(k):
        return min(delta(rows,k,split="val").mean() for rows in groups.values())
    common = {}
    for metric in ("auc", "accuracy", "f1"):
        common[metric] = {k for k in keys if all(delta(rows,k,metric).mean() > 1e-7 for rows in groups.values())}
    overlap = common["accuracy"] & common["f1"]
    lines[4:4] = [
        f'两图测试宏 AUC 同时上升的关系共 {len(common["auc"])} 种，测试准确率与 Macro-F1 在两图同时上升的关系有 '
        + ("、".join(sorted(overlap)) if overlap else "0 种") + "。这些交集是事后统计，尚不能证明泛化。",
        ""]
    for k in sorted(keys, key=criterion, reverse=True):
        fields = [k]
        for rows in groups.values():
            d = delta(rows,k)
            fields.extend([f'{delta(rows,k,split="val").mean():+.3f}', f"{d.mean():+.3f}", win(d),
                           f'{delta(rows,k,"accuracy").mean():+.3f}', f'{delta(rows,k,"f1").mean():+.3f}'])
        lines.append(("|" + "|".join(fields) + "|").replace("|-0.000|", "|0.000|"))
    for name, rows in groups.items():
        lines += ["", f"## {name.title()} 逐类测试 AUC 变化", "",
                  "|关系|类别 0|类别 1|类别 2|类别 3|类别 4|", "|---|---:|---:|---:|---:|---:|"]
        for k in ["concat","interaction","shuffle",*keys]:
            diff = 100*(arr(rows,k,"test","auc") - arr(rows,"H","test","auc")).mean(0)
            lines.append("|"+k+"|"+"|".join(f"{v:+.2f}" for v in diff)+"|")
    (RESULTS/"common.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def summary():
    lines = ["# Actor 与 Chameleon 的 28 种轨道融合实验", "",
             "两图采用同一套输入与训练规则。28 种轨道全部保留，不按数据集或测试排名筛选。"
             "本地 Actor 有 7,600 个节点，filtered Chameleon 有 890 个节点。", "",
             "## IGNN 端到端类别分数融合", "",
             "每个固定划分用训练集内部五折生成 5 个类别的折外 SVM 分数。验证和测试节点用五个模型的均值。"
             "标准化后用零初始化的 5×5 矩阵映射到 IGNN 分类分数并相加，随 IGNN 联合训练。"
             "基线直接复用种子 42–51 的 10 条记录。关闭分数指在同一个训练完成的检查点移除结构贡献。", "",
             "|图|基线 Acc|融合 Acc|ΔAcc|胜/平/负|基线 F1|融合 F1|ΔF1|关闭分数 Acc|预测改变率|",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for name in DATASETS:
        rows, refs = read(RESULTS/name/"stack.json"), load_baseline(name)
        assert len(rows)==10 and all(all(r[k] == b[k] for k in ("dataset","split","seed","split_hash","config"))
                                     for r,b in zip(rows,refs))
        fields = [f"[{name.title()}]({name}/stack.json)"]
        for key in ("test_accuracy","test_macro_f1"):
            a,b = (np.array([r[key] for r in rr]) for rr in (rows,refs))
            fields.extend([fmt(b),fmt(a),f"{100*(a-b).mean():+.2f}"])
            if key=="test_accuracy":
                fields.append(win(a-b))
        fields.extend([f"{100*np.mean([r[key] for r in rows]):.2f}" for key in ("no_score_accuracy","score_flip_rate")])
        lines.append("|"+"|".join(fields)+"|")
    lines += ["", "### 同一检查点的结构贡献", "",
              "在已训练的融合模型中，分别保留和关闭结构分数。其差值衡量当前模型对结构的依赖，无法替代原主干对照。"
              "两图共用相同训练规则，各自学习参数。折外训练中若线性 SVM 达到迭代上限，"
              "从当前解继续以 L-BFGS-B 优化相同的带类别权重、L2 正则和平方铰链损失的目标。", "",
              "|图|保留分数 ΔAcc|保留分数 ΔF1|ΔAcc 胜/平/负|", "|---|---:|---:|---:|"]
    for name in DATASETS:
        rows = read(RESULTS/name/"stack.json")
        a = 100*np.array([r["test_accuracy"] - r["no_score_accuracy"] for r in rows])
        f = 100*np.array([r["test_macro_f1"] - r["no_score_f1"] for r in rows])
        lines.append(f"|{name.title()}|{a.mean():+.2f}|{f.mean():+.2f}|{win(a)}|")
    lines += ["","## 冻结表示对照", "",
              "H 来自验证选中的缓存隐藏表示。用同一个岭分类器比较 H、拼接 [H,S]、交互 [H,H⊗S]、"
              "同度打乱 S 后的交互。H 和 S 按训练列标准化并各除以维数的平方根，岭惩罚为 0.01 × 训练节点数。"
              "交互项借助两个 Gram 矩阵的逐元素积计算。冻结探针使用新分类器，分数只在本表内比较。", "",
              "|图|读出|Acc|ΔAcc|Macro-F1|ΔF1|宏 AUC|ΔAUC|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in DATASETS:
        rows = read(RESULTS/name/"fusion.json")
        assert len(rows)==10
        for k in ["H","concat","interaction","shuffle"]:
            fields = [f"[{name.title()}]({name}/fusion.json)", k]
            for metric in ("accuracy","f1","auc"):
                fields.extend([f'{100*arr(rows,k,"test",metric).mean():.2f}', f'{delta(rows,k,metric).mean():+.2f}'])
            lines.append("|"+"|".join(fields)+"|")
    lines += ["", "## 逐类结构分类与跨图比较", "",
              "[Actor 完整排名](actor/rankings.md) · [Chameleon 完整排名](chameleon/rankings.md) · [两图 28 种轨道补充效果](common.md)", "",
              "|图|协议|按测试事后取每类最大 AUC 的平均值|验证选优测试宏 AUC|全 28 种宏 AUC|",
              "|---|---|---:|---:|---:|"]
    for name in DATASETS:
        for kind,label in PROTOCOLS.items():
            cases = list(read(RESULTS/name/(kind+".json")).values())
            best = np.mean([c["scores"][c["ranking"][0]]["mean"] for c in cases])
            all_auc = np.mean([c["scores"]["all"]["mean"] for c in cases])
            val = "—" if kind=="paper80" else f'{100*np.mean([c["validation_choice"]["test"] for c in cases]):.2f}'
            lines.append(f"|{name.title()}|{label}|{100*best:.2f}|{val}|{100*all_auc:.2f}|")
    lines += ["", "## 方法及复现", "",
              "每轨道 5 维，组合共 140 维。复用本地无向轨道计数，参考[论文](https://www.nature.com/articles/s41598-026-44410-x)和"
              "[作者分类脚本](https://github.com/samwindels/gradco_analysis/blob/main/src/train_ovr_per_class.py)，"
              "每类独立训练带类别平衡的 LinearSVC，C=1。作者流程对全图无标签特征标准化，按二值标签分层随机划分 10 次，测试占 20%。"
              "固定划分为仓库的 48/32/20，标准化只拟合训练节点。两组数据版本及随机数实现与作者环境可能不同。", "",
              "作者式嵌入按[其 OPMI 实现](https://github.com/samwindels/gradco_analysis/blob/main/src/orbit_ppmi.py)先对每个矩阵加单位阵，"
              "再计算正 OPMI，按[其截断 SVD 流程](https://github.com/samwindels/gradco_analysis/blob/main/src/compute_svd.py)取前 5 列。"
              "本次使用稀疏计算并固定 SVD 种子 42。旧嵌入直接取原缓存，无单位阵，直接做 5 维随机 SVD。"
              "类别编号为 0–4。测试 AUC 排名是事后描述，不能作为无偏选优性能。", "",
              "下列命令在仓库根目录执行，依赖本地轨道矩阵和已缓存的 IGNN 表示。", "",
              "```powershell", "python -B orbit_probe.py --ovr --datasets actor chameleon",
              "python -B orbit_stack.py --datasets actor chameleon", "python -B orbit_ovr_report.py", "```"]
    (RESULTS/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(l for l in lines if l.startswith("|")))


if __name__ == "__main__":
    for graph in DATASETS:
        rank_report(graph)
    joint_report()
    summary()
