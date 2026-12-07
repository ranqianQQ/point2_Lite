"""Audit paired results and generate the per-graph and cross-graph summaries."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
NAMES = ("chameleon","actor","squirrel")
ACC, F1 = "test_accuracy","test_macro_f1"
MODES = {"base":"基线","count":"仅四环数","count_shuffle":"同度打乱四环数",
         "orbit":"四环数＋分散度","shuffle":"四环数＋同组打乱分散度"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(rows,field):
    return [100*r[field] for r in rows]


def differences(left,right,field):
    assert [(r["split"],r["split_hash"],r["config"],r["seed"]) for r in left] == [
        (r["split"],r["split_hash"],r["config"],r["seed"]) for r in right]
    return [100*(a[field]-b[field]) for a,b in zip(left,right)]


def wtl(values):
    # Float32 accuracies can leave a few millionths of a percentage point
    # when equal and opposite changes in the number correct cancel across seeds.
    wins=sum(v>1e-5 for v in values)
    losses=sum(v< -1e-5 for v in values)
    return f"{wins}/{len(values)-wins-losses}/{losses}"


def write_dataset(name):
    d=ROOT/name
    graph=read(d/"graph.json")
    select=read(d/"selection.json")
    modes={}
    cells=[]
    extra_path=d/"test_count_shuffle_1042_0.2.json"
    has_extra=extra_path.exists() and len(read(extra_path))==10
    for seed in (42,1042):
        second_modes=("base","count","count_shuffle") if has_extra else ("base","count")
        for mode in MODES if seed==42 else second_modes:
            path=d/f"test_{mode}_{seed}_0.2.json"
            rr=read(path)
            assert [r["split"] for r in rr]==list(range(10))
            assert [r["seed"] for r in rr]==list(range(seed,seed+10))
            assert all(r["dataset"]==name and r["mode"]==mode and r["config"]==graph["config"] for r in rr)
            assert all("best_test_accuracy" not in r for r in rr)
            if mode!="base":
                assert all(r["four_cycle"]["max_abs_hop_shift"]<=0.05001 for r in rr)
            modes[seed,mode]=rr
            acc,f1=scores(rr,ACC),scores(rr,F1)
            cells.append(f"| {MODES[mode]} | {seed}–{seed+9} | {mean(acc):.2f} ± {stdev(acc):.2f} | {mean(f1):.2f} ± {stdev(f1):.2f} | [JSON]({path.name}) |")
    base,count,null,orbit,shuffle=[modes[42,m] for m in ("base","count","count_shuffle","orbit","shuffle")]
    base2,count2=modes[1042,"base"],modes[1042,"count"]
    assert [r["split_hash"] for r in base]==[r["split_hash"] for r in base2]
    def contrast(label,left,right):
        a=differences(left,right,ACC)
        f=differences(left,right,F1)
        return f"| {label} | {mean(a):+.2f} | {median(a):+.2f} | {wtl(a)} | {mean(f):+.2f} |"
    first=[differences(count,base,field) for field in (ACC,F1)]
    second=[differences(count2,base2,field) for field in (ACC,F1)]
    paired=[[mean(v) for v in zip(l,r)] for l,r in zip(first,second)]
    ng=[r["four_cycle"] for r in null]
    selected=select["selected"]
    suffix=count[3:] if selected==.2 else read(d/f"test_count_42_{selected:g}.json")
    assert [r["split"] for r in suffix]==list(range(3,10))
    chosen_acc,chosen_f1=[mean(differences(suffix,base[3:],f)) for f in (ACC,F1)]
    untreated=mean(first[0][3:])
    degree_delta=mean(differences(count,null,ACC))
    degree_f1=mean(differences(count,null,F1))
    shift=100*mean(r["four_cycle"]["mean_abs_hop_shift"] for r in count)
    extra_acc=extra_f1=None
    extra_lines=[]
    if has_extra:
        extra=modes[1042,"count_shuffle"]
        extra_acc=mean(differences(count2,extra,ACC))
        extra_f1=mean(differences(count2,extra,F1))
        extra_lines.append(contrast("仅四环数 − 同度打乱四环数，1042 组",count2,extra))
    lines=[f"# {name.title()} 四环实验","",
           f"共 {graph['nodes']:,} 个节点、{graph['edges']:,} 条无向非自环边。无弦四环 {graph['cycles']:,} 个，覆盖 {graph['covered']:,} 个节点（{graph['covered']/graph['nodes']:.1%}）。",
           "", "每组使用相同十个固定划分。数值为验证选模后的测试百分数，报告均值与样本标准差。固定偏置上限 0.2。", "",
           "| 组别 | 模型种子 | Accuracy | Macro-F1 | 逐划分结果 |","|---|---|---:|---:|---|",*cells,"",
           "## 同划分差值（百分点）","","| 对照 | Accuracy 均差 | Accuracy 中位差 | 胜/平/负 | Macro-F1 均差 |","|---|---:|---:|---:|---:|",
           contrast("仅四环数 − 基线，42 组",count,base),contrast("仅四环数 − 基线，1042 组",count2,base2),
           f"| 两组种子在同一划分内先求均值 | {mean(paired[0]):+.2f} | {median(paired[0]):+.2f} | {wtl(paired[0])} | {mean(paired[1]):+.2f} |",
           contrast("仅四环数 − 同度打乱四环数，42 组",count,null),*extra_lines,contrast("真实分散度 − 仅四环数",orbit,count),
           contrast("真实分散度 − 打乱分散度",orbit,shuffle),contrast("打乱分散度 − 基线",shuffle,base),
           "",f"同度打乱四环数时，{ng[0]['eligible_nodes']} 个节点所在的度数组内至少有两个不同的计数。实际改动 {min(g['changed_nodes'] for g in ng)}–{max(g['changed_nodes'] for g in ng)} 个节点。真实四环数在第一组种子所选检查点上，直接改变一跳权重的平均绝对幅度为 {shift:.3f} 个百分点。",
           "", "## 针对仅四环数的上限选择","",
           "使用划分 0–2 的验证准确率选择上限。" + "、".join(f"{k} → {v:.2%}" for k,v in select["scores"].items())+"。平局依次优先 0.2、0.1、0.4。",
           f"入选 {selected:g}。在其余七个划分上，入选值相对基线的 Accuracy 差为 {chosen_acc:+.2f}，Macro-F1 差为 {chosen_f1:+.2f} 个百分点。同七个划分上固定 0.2 的 Accuracy 差为 {untreated:+.2f} 个百分点。",
           "", "## 仅四环数逐划分复核","","| 划分 | Accuracy 差，42 组 | Accuracy 差，1042 组 | 两组均差 | 两组 Macro-F1 均差 |","|---|---:|---:|---:|---:|"]
    for i in range(10):
        lines.append(f"| {i} | {first[0][i]:+.2f} | {second[0][i]:+.2f} | {paired[0][i]:+.2f} | {paired[1][i]:+.2f} |")
    (d/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    return dict(name=name,first=mean(first[0]),second=mean(second[0]),acc=mean(paired[0]),f1=mean(paired[1]),wins=wtl(paired[0]),degree=degree_delta,degree_f1=degree_f1,degree2=extra_acc,degree2_f1=extra_f1,selected=selected,tuned=chosen_acc,tuned_f1=chosen_f1)


def summary(rows):
    lines=["# Chameleon、Actor 与 Squirrel 的四环辅助实验","",
           "主比较将偏置上限统一固定为 0.2，在原有主干配置下比较仅四环数与无辅助基线。每张图使用十个固定划分、两组训练种子。同划分先对种子求均值，再汇总十个划分。差值单位为百分点。",
           "", "| 数据集 | Accuracy 差，42–51 | Accuracy 差，1042–1051 | 两组均差 | Macro-F1 均差 | 划分胜/平/负 |","|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| [{r['name'].title()}]({r['name']}/comparison.md) | {r['first']:+.2f} | {r['second']:+.2f} | {r['acc']:+.2f} | {r['f1']:+.2f} | {r['wins']} |")
    lines+=["","## 两组训练种子的绝对成绩","",
            "每格为 Accuracy / Macro-F1（%）。",
            "","| 数据集 | 原主干 | 仅四环数 | 同度打乱四环数 |","|---|---:|---:|---:|"]
    for r in rows:
        cells=[]
        for mode in ("base","count","count_shuffle"):
            paired_rows=[v for s in (42,1042) for v in read(ROOT/r["name"]/f"test_{mode}_{s}_0.2.json")]
            cells.append(f"{mean(scores(paired_rows,ACC)):.2f} / {mean(scores(paired_rows,F1)):.2f}")
        lines.append(f"| {r['name'].title()} | "+" | ".join(cells)+" |")
    lines+=["","| 数据集 | 真实四环数相对同度打乱 Accuracy 差，42 组 | 同对照 Accuracy 差，1042 组 | 同对照 Macro-F1 差，两组均值 | 验证入选上限 | 后七划分相对基线 Accuracy 差 | 后七划分 Macro-F1 差 |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['name'].title()} | {r['degree']:+.2f} | {r['degree2']:+.2f} | {mean([r['degree_f1'],r['degree2_f1']]):+.2f} | {r['selected']:g} | {r['tuned']:+.2f} | {r['tuned_f1']:+.2f} |")
    lines+=["","使用本地 filtered 版 Chameleon、Squirrel 和 Actor，固定仓库配置。每次最多 2,000 轮，沿用各自早停设置；测试集仅用于验证所选检查点。各对照核验模型种子和划分哈希。Chameleon、Actor 的已有兼容记录在 JSON 的 source 字段注明，Squirrel 的四环实验全部重新训练。",
            "", "‘同度打乱四环数’保留每个度数组的计数分布，打乱计数与节点之间的对应；‘同组打乱分散度’保留每个节点的四环数，只在同度、同计数的节点间打乱分散度。两项检验回答不同问题。",
            "", "两组训练种子复用同一套节点划分。调参单独使用划分 0–2 的验证分数，报告余下 3–9 的对照；这些划分仍来自同一张图。"]
    audit_path=ROOT/"structure_audit.json"
    if audit_path.exists():
        audit=read(audit_path)
        lines+=["","## 结构计数复核","",
                "另用简单四环总数减去诱导菱形数及三倍四团数，逐图核对无弦四环数。节点度数与四环数的 Spearman 秩相关说明了同度打乱对照的重要性。[复核数据](structure_audit.json)","",
                "| 图 | 无弦四环数 | 节点度数与四环数秩相关 |","|---|---:|---:|"]
        for r in rows:
            g=audit[r["name"]]
            lines.append(f"| {r['name'].title()} | {g['induced_cycles']:,} | {g['degree_count_spearman']:.3f} |")
    lines+=["","在仓库根目录执行以下命令可以续跑实验并重新生成结果表。","",
            "```powershell","$env:MKL_THREADING_LAYER='SEQUENTIAL'",
            "python -B exp_results/c4_three_graphs_20261202/run.py chameleon actor squirrel",
            "python -B exp_results/c4_three_graphs_20261202/report.py chameleon actor squirrel","```"]
    (ROOT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("names",nargs="+",choices=NAMES)
    args=p.parse_args()
    rows=[write_dataset(n) for n in args.names]
    if set(args.names)==set(NAMES):
        summary(rows)
    for record in rows:
        print(json.dumps(record,ensure_ascii=False))
