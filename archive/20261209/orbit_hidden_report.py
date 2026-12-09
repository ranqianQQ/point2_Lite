"""Paired test results for Hidden27 and the matched degree-shuffle control."""
import argparse
from statistics import mean

from models.orbit_operator import HIDDEN_VARIANTS, ORBIT_KEYS, SHUFFLED
from orbit_baseline import read
from orbit_hidden_experiment import DATASETS, OUT, references
from orbit_operator_report import KEYS, changes, diff, pm, signs


def collect(name):
    groups, paths = references(name)
    for variant, mode in HIDDEN_VARIANTS.items():
        path = OUT / name / f"{mode}.json"
        rows = read(path)
        if len(rows) != 10:
            raise ValueError(f"Incomplete result in {path}")
        for row, ref in zip(rows, groups["Baseline"]):
            if (row["variant"] != variant or row["max_epochs"] != 2000
                    or row["input_stage"] != "hidden"
                    or tuple(row["orbit_operator"]["weights"]) != ORBIT_KEYS[1:]
                    or row["shuffle_seed"] != (ref["seed"]+10000 if mode in SHUFFLED else None)
                    or any(row[k] != ref[k] for k in ("dataset", "split", "seed", "split_hash", "config"))):
                raise ValueError(f"Incompatible run in {path}, split {ref['split']}")
        groups[mode] = rows
        paths[mode] = path
    for real, shuffled in zip(groups["Hidden27"], groups["HiddenShuffle27"]):
        if real["aux_parameters"] != shuffled["aux_parameters"]:
            raise ValueError("Real and shuffled auxiliary parameter counts differ")
    return groups, paths


def section(name):
    groups, paths = collect(name)
    real = groups["Hidden27"]
    lines = [f"## {name.title()}", "",
             "|模型|Accuracy %|Macro-F1 %|修正范数比 %|",
             "|---|---:|---:|---:|"]
    for label, rows in groups.items():
        path = paths[label]
        url = (path.relative_to(OUT).as_posix() if OUT in path.parents
               else "../" + path.relative_to(OUT.parent).as_posix())
        ratio = "—" if label == "Baseline" else f'{100*mean(r["orbit_operator"]["correction_norm_ratio"] for r in rows):.2f}'
        lines.append(f"|[{label}]({url})|{pm(rows, KEYS[0])}|{pm(rows, KEYS[1])}|{ratio}|")
    lines += ["", "### Hidden27 减去各对照", "",
              "|对照|ΔAcc|胜/平/负|ΔF1|胜/平/负|", "|---|---:|---:|---:|---:|"]
    differences = {}
    for label in ("Baseline", "Aligned27", "HiddenShuffle27"):
        a, f = [changes(real, groups[label], k) for k in KEYS]
        differences[label] = (a, f)
        lines.append(f"|{label}|{diff(a)}|{signs(a)}|{diff(f)}|{signs(f)}|")
    print("\n".join(lines), flush=True)
    lines += ["", "### 逐划分配对差值", "",
              "各列为 Hidden27 相对所列对照的 ΔAcc / ΔF1，单位为百分点。", "",
              "|划分|种子|Baseline|Aligned27|HiddenShuffle27|", "|---:|---:|---:|---:|---:|"]
    for i, row in enumerate(real):
        cells = [f"{a[i]:+.2f} / {f[i]:+.2f}" for a, f in differences.values()]
        lines.append(f"|{i}|{row['seed']}|" + "|".join(cells) + "|")
    return lines, differences


def write_report(names):
    sections, table = [], []
    for name in names:
        lines, delta = section(name)
        sections += lines + [""]
        a, f = delta["Baseline"]
        sa, sf = delta["HiddenShuffle27"]
        both = sum(x > 0 and y > 0 for x, y in zip(a, sa))
        table.append(f"|{name.title()}|{diff(a)}|{diff(sa)}|{diff(f)}|{diff(sf)}|{both}/10|")
    lines = ["# OrbitHidden27 零跳隐藏表示实验", "",
             "沿用各图默认 IGNN 配置，训练 Hidden27 和 HiddenShuffle27 两组，复用 Baseline、Aligned27。"
             "固定划分 0–9，种子 42–51，最多 2,000 轮，沿用原早停。按验证集准确率选检查点。"
             "测试指标报告均值 ± 样本标准差，按数据集、配置、划分、种子及划分指纹配对。", "",
             "## 相对主干和同度打乱的差值", "",
             "差值均以百分点计。最后一列统计 Hidden27 的准确率在同一划分严格超过主干和打乱对照的次数。", "",
             "|数据集|ΔAcc 对主干|ΔAcc 对打乱|ΔF1 对主干|ΔF1 对打乱|同时胜出|",
             "|---|---:|---:|---:|---:|---:|", *table, "",
             "## 实验设置", "",
             "Hidden27 复用首层已计算的零跳变换输出，查询和 27 种关系传播共享该张量，梯度回传至主干。"
             "各关系保留方向、独立行归一化，不含 0-0。共享 32 维投影，沿用原有 FiLM、GELU、节点注意力和首层融合后的门控残差。"
             "输出映射零初始化。原 Aligned27 在 Chameleon 使用首层预投影，在 Squirrel 和 Wisconsin 使用原始输入。"
             "切换输入可能同时改变辅助投影的参数量。", "",
             "HiddenShuffle27 在原图度数相同的节点内随机置换，种子为训练种子加 10,000。"
             "同一划分的全部算子共用同一个行列置换，主干图和节点属性不动。两组的可训练参数量相同。"
             "修正范数比按验证选中检查点的首层增量与主干融合结果的全图 Frobenius 范数之比计算，再跨划分取均值。"
             "不同划分可能共享节点，胜平负只作描述。", "", *sections,
             "## 复现", "", "在仓库根目录运行，已保存的划分会复用。", "",
             "```powershell", "$env:MKL_THREADING_LAYER='SEQUENTIAL'",
             "python -B -u orbit_hidden_experiment.py --datasets chameleon squirrel wisconsin",
             "python -B orbit_hidden_report.py", "```"]
    filename = "summary.md" if set(names) == set(DATASETS) else "_".join(names) + ".md"
    (OUT / filename).write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    write_report(parser.parse_args().datasets)
