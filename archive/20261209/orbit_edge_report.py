"""Summarize completed paired OrbitEdge experiments without training any model."""
import argparse
from statistics import mean, stdev

from orbit_baseline import load_baseline, read
from orbit_edge_experiment import DATASETS, EDGE_VARIANTS, OUT

KEYS = ("test_accuracy", "test_macro_f1")
FULL = "OrbitEdge-27"


def pm(rows, key):
    v = [100*r[key] for r in rows]
    return f"{mean(v):.2f} ± {stdev(v):.2f}"


def delta(rows, ref, key):
    return [100*(r[key]-b[key]) for r,b in zip(rows,ref)]


def diff(v):
    return f"{mean(v):+.2f}" if abs(mean(v)) >= .005 else "0.00"


def signs(v):
    return "/".join(str(n) for n in (sum(x>0 for x in v), sum(x==0 for x in v), sum(x<0 for x in v)))


def report(name):
    dest = OUT / name
    base = load_baseline(name)
    groups = {"Baseline": base}
    for variant, mode in EDGE_VARIANTS.items():
        rows = read(dest/f"{mode}.json")
        if len(rows) != 10 or any(row["variant"] != variant or
                any(row[k] != b[k] for k in ("seed","split","dataset","split_hash","config"))
                for row,b in zip(rows,base)):
            raise ValueError(f"Unpaired records for {name}/{mode}")
        groups[mode] = rows
    lines = [f"## {name.title()}", "",
             "|方案|Accuracy %|ΔAcc|Macro-F1 %|ΔF1|准确率胜/平/负|边权平均相对变化 %|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, rows in groups.items():
        a,f = (delta(rows,base,k) for k in KEYS)
        if mode == "Baseline":
            label = f"[Baseline](../c4_three_graphs_20261202/{name}/test_base_42_0.2.json)"
            change = "—"
        else:
            label = f"[{mode}]({name}/{mode}.json)"
            change = f'{100*mean(r["edge_gate"]["mean_abs_weight_change"] for r in rows):.3f}'
        lines.append(f"|{label}|{pm(rows,KEYS[0])}|{diff(a)}|{pm(rows,KEYS[1])}|{diff(f)}|{signs(a)}|{change}|")
    lines += ["", "### OrbitEdge-27 相对各对照的变化", "",
              "|对照|ΔAcc|Acc 胜/平/负|ΔF1|F1 胜/平/负|", "|---|---:|---:|---:|---:|"]
    comparisons = ("AttrEdge","OrbitEdge-Shuffle","OrbitEdge-18")
    for mode in comparisons:
        a,f = (delta(groups[FULL],groups[mode],k) for k in KEYS)
        lines.append(f"|{mode}|{diff(a)}|{signs(a)}|{diff(f)}|{signs(f)}|")
    worst = max(r["edge_gate"]["max_relative_row_error"] for mode in EDGE_VARIANTS.values()
                for r in groups[mode])
    lines += ["", f"验证入选检查点的最大相对行和误差为 {worst:.2e}。", "",
              "### 逐划分差值", "",
              "以 OrbitEdge-27 减去表头方案，每格为 ΔAcc / ΔF1。", "",
              "|划分|Baseline|AttrEdge|OrbitEdge-Shuffle|OrbitEdge-18|", "|---|---:|---:|---:|---:|"]
    for i in range(10):
        fields = [str(i)]
        for mode in ("Baseline", *comparisons):
            fields.append(" / ".join(f"{delta(groups[FULL],groups[mode],k)[i]:+.2f}" for k in KEYS))
        lines.append("|" + "|".join(fields) + "|")
    print("\n".join(lines[:17]))
    return lines


def write_report(names):
    lines = ["# IGNN 边权重分配实验", "",
             "使用仓库固定划分 0–9 和种子 42–51。沿用各图配置、早停和 2,000 轮上限，按验证准确率选检查点，仅在入选检查点评估测试集。"
             "原始主干基线来自已有记录。报告 10 个划分的均值和样本标准差。差值按相同划分和种子配对，以百分点计。", "",
             "四个方案都从原始属性经 LayerNorm、独立的 32 维查询和键投影计算边分数。AttrEdge 仅用属性，"
             "OrbitEdge-18 另加 18 个有向角色计数的 log(1+x)，OrbitEdge-27 再加 9 个非邻接轨道的精确 PPMI 行余弦相似度。"
             "打乱对照对无向边整体置换 27 维向量，并随机翻转方向，正反向角色始终配对。自环不参与打乱。", "",
             "门控网络有一个 32 维 ReLU 隐藏层，输出层权重和偏置从零初始化。非自环倍率为 1 + 0.5 tanh(g)，自环倍率固定为 1。"
             "随后包括自环在内的整行等比例归一化，保持原行和，自环的最终权重可能随之变化。"
             "每次前向计算一份矩阵，所有层共享。边权变化指非自环的归一化后权重相对原权重的绝对变化率均值。", ""]
    for name in names:
        lines += report(name) + [""]
    lines += ["## 复现", "",
              "在仓库根目录运行以下命令。已完成的划分可直接复用。", "",
              "```powershell", "$env:MKL_THREADING_LAYER='SEQUENTIAL'",
              "python -B orbit_edge_experiment.py --datasets actor chameleon",
              "python -B orbit_edge_report.py", "```", "",
              "完整方案也可通过训练入口的 `--variant plainNodefuse_channel_OrbitEdge` 单独训练。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    write_report(parser.parse_args().datasets)
