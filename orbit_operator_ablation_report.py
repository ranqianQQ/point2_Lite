"""Compare input sharing and 0-0 ablations without fitting any model."""
import argparse
from statistics import mean

from config import MODEL_SETTINGS
from models.orbit_operator import SHUFFLED, input_stage, relation_keys
from orbit_baseline import load_baseline, read
from orbit_operator_experiment import ABLATION_OUT, DATASETS, OUT, ablations, controls
from orbit_operator_report import KEYS, changes, diff, pm, signs


def load_groups(name, matched):
    base = load_baseline(name)
    groups = {"Baseline": base}
    links = {"Baseline": f"../c4_three_graphs_20261202/{name}/test_base_42_0.2.json"}
    variants = {"plainNodefuse_channel_OrbitOperator": "Raw28", **ablations(name)}
    if matched:
        variants.update(controls(name))
        if "AlignedHop" not in variants.values():
            variants["plainNodefuse_channel_HopOperator"] = "Hop"
    for variant, mode in variants.items():
        reused = mode in ("Raw28", "Hop")
        filename = "Node.json" if mode == "Raw28" else f"{mode}.json"
        path = (OUT if reused else ABLATION_OUT)/name/filename
        rows = read(path)
        expected = relation_keys(mode)
        if len(rows) != 10:
            raise ValueError(f"Incomplete records in {path}")
        for row, ref in zip(rows, base):
            if (row["variant"] != variant or row["max_epochs"] != 2000
                    or row.get("input_stage", "raw") != input_stage(mode, MODEL_SETTINGS[name])
                    or row["shuffle_seed"] != (ref["seed"]+10000 if mode in SHUFFLED else None)
                    or tuple(row["orbit_operator"]["weights"]) != expected
                    or any(row[k] != ref[k] for k in ("dataset", "seed", "split", "split_hash", "config"))):
                raise ValueError(f"Mismatched records in {path}")
        groups[mode] = rows
        links[mode] = ("../" + OUT.name + "/" if reused else "") + f"{name}/{path.name}"
    return groups, links


def ratio(rows):
    return 100 * mean(r["orbit_operator"]["correction_norm_ratio"] for r in rows)


def report(name, matched=True):
    groups, links = load_groups(name, matched)
    base = groups["Baseline"]
    order = [m for m in ("Baseline", "Raw28", "Drop28", "Aligned28", "Raw00", "Raw27",
                         "Aligned00", "Aligned27", "AlignedShuffle27", "AlignedHop", "Hop") if m in groups]
    lines = [f"## {name.title()}", "",
             "|方案|Accuracy %|ΔAcc|胜/平/负|Macro-F1 %|ΔF1|胜/平/负|修正范数比 %|辅助参数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in order:
        rows = groups[m]
        a, f = [changes(rows, base, k) for k in KEYS]
        stats = f"{ratio(rows):.2f}|{rows[0]['aux_parameters']}" if m != "Baseline" else "—|0"
        lines.append(f"|[{m}]({links[m]})|{pm(rows, KEYS[0])}|{diff(a)}|{signs(a)}|"
                     f"{pm(rows, KEYS[1])}|{diff(f)}|{signs(f)}|{stats}|")
    pairs = [("Drop28", "Raw28"), ("Aligned28", "Drop28"), ("Aligned28", "Raw28"),
             ("Aligned00", "Raw00"), ("Aligned27", "Raw27")]
    for stage in ("Raw", "Aligned"):
        pairs += [(stage + left, stage + right) for left, right in (("28", "00"), ("27", "00"), ("28", "27"))]
    candidate = "Aligned27" if "Aligned27" in groups else "Raw27"
    pairs.extend((candidate, m) for m in ("AlignedShuffle27", "AlignedHop", "Hop"))
    lines += ["", "### 配对差值（左减右）", "",
              "|对比|ΔAcc|胜/平/负|ΔF1|胜/平/负|修正范数比变化（百分点）|",
              "|---|---:|---:|---:|---:|---:|"]
    for left, right in pairs:
        if left not in groups or right not in groups:
            continue
        lrows, rrows = groups[left], groups[right]
        a, f = [changes(lrows, rrows, k) for k in KEYS]
        lines.append(f"|{left} − {right}|{diff(a)}|{signs(a)}|{diff(f)}|{signs(f)}|"
                     f"{ratio(lrows)-ratio(rrows):+.2f}|")
    print("\n".join(lines), flush=True)
    if "Aligned27" in groups:
        lines += ["", "### 去掉 0-0 的效果是否随输入改变", "",
                  "对每个划分计算 (Aligned27 − Aligned28) − (Raw27 − Raw28)。"
                  "正值表示共享投影后去掉 0-0 更有利。该差值描述两项改动的交互，不能确定具体机制。", ""]
        for label, key in zip(("Accuracy", "Macro-F1"), KEYS):
            aligned = changes(groups["Aligned27"], groups["Aligned28"], key)
            raw = changes(groups["Raw27"], groups["Raw28"], key)
            interaction = [a-r for a, r in zip(aligned, raw)]
            lines.append(f"- {label} 从 {diff(raw)} 变为 {diff(aligned)} 个百分点，"
                         f"差上差 {diff(interaction)} 个百分点，正/零/负为 {signs(interaction)}。")
    lines += ["", "### 各划分相对主干的 ΔAcc / ΔF1（百分点）", "",
              "|划分|" + "|".join(order[1:]) + "|", "|---|" + "---:|" * (len(order)-1)]
    for i in range(10):
        cells = [" / ".join(f"{changes(groups[m], base, k)[i]:+.2f}" for k in KEYS) for m in order[1:]]
        lines.append(f"|{i}|" + "|".join(cells) + "|")
    return lines


def write_report(names, matched=True):
    lines = ["# OrbitOperator 输入共享与 0-0 关系消融", "",
             "沿用 IGNN 原配置和早停，上限 2,000 轮。每图固定划分 0–9、种子 42–51，按验证准确率选检查点。"
             "测试指标为均值 ± 样本标准差，按划分、种子和划分指纹配对，差值以百分点计。"
             "主表相对 Baseline，胜平负按未舍入的逐划分指标计算。复用已有 Baseline 和 Node（Raw28）。", "",
             "- Raw 使用原始属性。Drop28 与主干共用同一次输入 Dropout 的结果，保留原维度与独立投影。"
             "Aligned 直接共用首层预投影的输出，查询与传播都使用同一张量，梯度回传到预投影。"
             "Aligned 同时改变辅助参数量和梯度路径，不能把它与 Raw 的差异全部归因于 Dropout。",
             "- Actor 没有预投影，输入 Dropout 为 0，三种输入一致，按关系集合各统计一次。"
             "Chameleon 预投影包含 0.8 的 Dropout 和 128 维线性层。",
             "- 00 只用行归一化、无自环的原图邻接，唯一有效关系的注意力恒为 1。"
             "27 保留 18 种直接关系和 9 种非邻接关系，28 包含全部。"
             "28 减 00 估计加入其余关系的净变化，28 减 27 估计加入 0-0 的净变化。"
             "关系数变化也会改变可训练参数量和注意力竞争。",
             "- 首层融合后加入门控残差，辅助投影宽度 32，输出权重初始为零。"
             "修正范数比取验证选中检查点的全图 Frobenius 范数比 ‖增量‖ / ‖首层主干输出‖，再跨划分求均值。"
             "该比值不衡量分类贡献。", ""]
    if matched:
        lines += ["27 通道共享输入组完成后，追加同输入对照。AlignedShuffle27 在每个原图度数组内随机置换节点，"
                  "所有 27 个算子共用同一个行列置换，主干图和属性不变。AlignedHop 使用去对角后的 A、A²、A³，"
                  "有三个通道。Actor 复用原 Hop，AlignedShuffle27 使用原始属性。"
                  "未强制匹配修正范数。各划分可能共享测试节点，胜负数仅作描述。", ""]
    for name in names:
        lines += report(name, matched) + [""]
    lines += ["## 复现", "", "```powershell", "$env:MKL_THREADING_LAYER='SEQUENTIAL'",
              "python -B -u orbit_operator_experiment.py --ablate --datasets chameleon actor",
              "python -B -u orbit_operator_experiment.py --matched --datasets actor chameleon",
              "python -B orbit_operator_ablation_report.py", "```"]
    stem = "summary" if set(names) == set(DATASETS) else names[0]
    path = ABLATION_OUT/(stem + (".md" if matched else "_ablation.md"))
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["chameleon", "actor"])
    parser.add_argument("--ablation-only", action="store_true")
    args = parser.parse_args()
    write_report(args.datasets, not args.ablation_only)
