"""Report complete, split-paired OrbitOperator results and relation weights."""
import argparse
from statistics import mean, stdev

from models.orbit_operator import OPERATOR_VARIANTS, ORBIT_KEYS
from orbit_baseline import read, load_baseline
from orbit_operator_experiment import DATASETS, OUT

KEYS = ("test_accuracy", "test_macro_f1")


def pm(rows, key):
    values = [r[key]*100 for r in rows]
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def changes(rows, base, key):
    return [100*(r[key]-b[key]) for r,b in zip(rows,base)]


def diff(d):
    return f"{mean(d):+.2f}" if abs(mean(d)) >= .005 else "0.00"


def signs(d):
    return f"{sum(x>0 for x in d)}/{sum(x==0 for x in d)}/{sum(x<0 for x in d)}"


def weight(rows, key):
    return 100*mean(r["orbit_operator"]["weights"][key] for r in rows)


def report(name):
    refs = load_baseline(name)
    groups = {"Baseline": refs}
    for variant, mode in OPERATOR_VARIANTS.items():
        rows = read(OUT/name/f"{mode}.json")
        if len(rows) != 10 or any(row["variant"] != variant or
                any(row[k] != ref[k] for k in ("dataset","seed","split","split_hash","config"))
                for row,ref in zip(rows, refs)):
            raise ValueError(f"Incomplete or mismatched {name} {mode}")
        groups[mode] = rows
    node = groups["Node"]
    lines = [f"## {name.title()}", "",
             "|方案|Accuracy %|ΔAcc|Macro-F1 %|ΔF1|准确率胜/平/负|",
             "|---|---:|---:|---:|---:|---:|"]
    for mode, rows in groups.items():
        url = (f"../c4_three_graphs_20261202/{name}/test_base_42_0.2.json"
               if mode == "Baseline" else f"{name}/{mode}.json")
        a,f = [changes(rows, refs, k) for k in KEYS]
        lines.append(f"|[{mode}]({url})|{pm(rows,KEYS[0])}|{diff(a)}|{pm(rows,KEYS[1])}|{diff(f)}|{signs(a)}|")
    lines += ["", "### Node 减去各对照", "",
              "|对照|ΔAcc|胜/平/负|ΔF1|胜/平/负|", "|---|---:|---:|---:|---:|"]
    for mode, rows in groups.items():
        if mode != "Node":
            a,f = [changes(node, rows, k) for k in KEYS]
            lines.append(f"|{mode}|{diff(a)}|{signs(a)}|{diff(f)}|{signs(f)}|")
    lines += ["", "### 首层结构分支", "",
              "|方案|额外参数|平均有效通道数|修正范数比 %|平均门值|距均匀权重的总变差|0-0 权重 %|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, rows in groups.items():
        if mode == "Baseline":
            continue
        def avg(k):
            return mean(r["orbit_operator"][k] for r in rows)
        edge = "—" if mode == "Hop" else f'{weight(rows,"0-0"):.2f}'
        lines.append(f'|{mode}|{rows[0]["aux_parameters"]}|{avg("mean_active"):.2f}|'
                     f'{100*avg("correction_norm_ratio"):.3f}|{avg("mean_gate"):.3f}|'
                     f'{avg("mean_tv_from_uniform"):.5f}|{edge}|')
    print("\n".join(lines))
    lines += ["", "### 逐划分准确率和 Macro-F1 差值", "",
              "每格为相对同一划分主干的 ΔAcc / ΔF1。", "",
              "|划分|Node|Mean|Global|Shuffle|Hop|", "|---|---:|---:|---:|---:|---:|"]
    for i in range(10):
        cells = [" / ".join(f"{changes(groups[mode],refs,k)[i]:+.2f}" for k in KEYS)
                 for mode in OPERATOR_VARIANTS.values()]
        lines.append(f"|{i}|" + "|".join(cells) + "|")
    lines += ["", "### 轨道权重 %", "",
              "先在有可用关系的节点上取平均，再对 10 个划分取平均。缺失的关系在该节点权重为零。"
              "Mean 体现覆盖率对平均权重的影响。权重不能单独解释某个轨道的分类贡献。", "",
              "|轨道|Node|Mean|Global|Shuffle|Node − Mean|", "|---|---:|---:|---:|---:|---:|"]
    for key in sorted(ORBIT_KEYS, key=lambda k: -weight(node, k)):
        ww = [weight(groups[m],key) for m in ("Node","Mean","Global","Shuffle")]
        lines.append(f"|{key}|" + "|".join(f"{v:.3f}" for v in ww) + f"|{ww[0]-ww[1]:+.3f}|")
    return lines


def write_summary(names):
    lines = ["# OrbitOperator 独立关系传播", "",
             "每图 10 个固定划分，种子 42–51。复用同配置主干，按验证准确率选检查点，最多 2,000 轮，沿用各图早停。"
             "Accuracy 和 Macro-F1 给出测试均值和划分间样本标准差。差值按同划分、同种子配对，单位为百分点。", "",
             "只在第一层融合后加入结构分支。每种关系单独行归一化，保留方向，不额外加自环。"
             "原始属性固定，预计算各关系的邻域均值，再共用 32 维无偏置投影，与先投影后传播等价。"
             "各通道独立缩放、平移和 GELU 后再融合。无有效关系的节点不受修正。输出映射从零初始化。", "",
             "Node 使用节点级注意力，Mean 对有效关系等权，Global 在全图共享关系分数。"
             "Shuffle 同步置换所有轨道的行和列，置换限于相同原图度数的节点，原始 IGNN 图和属性保持不变。"
             "Hop 使用原始图的 A、A²、A³ 行归一化传播，去掉每个幂的对角项，采用相同节点注意力和融合架构。"
             "Hop 只有三个关系，独立关系参数略少。", "",
             "修正范数比为首层结构增量与原始融合结果的 Frobenius 范数之比，在验证选中的检查点统计。"
             "总变差为节点注意力与该节点有效关系均匀分布间 L1 距离的一半，再取节点平均。", ""]
    for name in names:
        lines += report(name) + [""]
    lines += ["## 运行方式", "", "在仓库根目录执行。已完成的划分会直接复用。", "",
              "```powershell", "$env:MKL_THREADING_LAYER='SEQUENTIAL'",
              "python -B orbit_operator_experiment.py --datasets actor chameleon",
              "python -B orbit_operator_report.py", "```", "",
              "单独训练主方案时，训练入口参数为 `--variant plainNodefuse_channel_OrbitOperator --final-test-only`。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    write_summary(p.parse_args().datasets)
