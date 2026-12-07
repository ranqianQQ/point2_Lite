"""Summarize completed dataset groups with split-matched contrasts."""

import json
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def write_report(name):
    root = ROOT / name
    sel = json.loads((root / "selection.json").read_text(encoding="utf8"))
    limit = sel["selected"]
    groups = {}
    lines = [f"# {name} 四环辅助实验", "",
             f"节点 {sel['nodes']}，无向非自环边 {sel['edges']}，无弦四环 {sel['chordless_cycles']}。"
             f"有四环的节点 {sel['covered_nodes']}，按度数和四环数精确分组后可交换分散度的节点 {sel['eligible_nodes']}。",
             "", "按真实分散度模型在划分 0–2 的验证准确率均值选上限，平局依次优先 0.2、0.1、0.4。"
             "三个候选的验证均值为 " + "、".join(f"{k} → {v:.2%}" for k,v in sel["grid"].items())
             + f"。入选值为 {limit:g}。各结构组采用同一入选值。", "",
             "所有主结果使用相同十个固定划分，在验证集选出的检查点上评估测试集。表中为百分数的均值 ± 样本标准差。", "",
             "| 组别 | 上限 | 排列偏移 | Accuracy | Macro-F1 | 分划分记录 |","|---|---:|---:|---:|---:|---|"]
    for path in sorted(root.glob("final_*.json")):
        rows = json.loads(path.read_text(encoding="utf8"))
        assert len(rows) == 10 and [r["split"] for r in rows] == list(range(10))
        r=rows[0]
        key=r["mode"],r["limit"],r["shuffle_offset"]
        groups[key]=rows
        assert all("best_test_accuracy" not in x for x in rows)
        def fmt(field):
            v=[x[field]*100 for x in rows]
            return f"{mean(v):.2f} ± {stdev(v):.2f}"
        lines.append(f"| {key[0]} | {key[1] if key[0]!='base' else '—'} | {key[2] if key[0]=='shuffle' else '—'} | {fmt('test_accuracy')} | {fmt('test_macro_f1')} | [JSON]({path.name}) |")
    base=groups["base",.2,0]
    for rows in groups.values():
        assert all((a["split_hash"],a["seed"],a["config"])==(b["split_hash"],b["seed"],b["config"]) for a,b in zip(base,rows))
    lines+=["","同划分差值的单位为百分点。最后一列只统计未用来选上限的划分 3–9。","",
            "| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |","|---|---:|---:|---:|---:|"]
    def pair(label,left,right):
        ds=[100*(a["test_accuracy"]-b["test_accuracy"]) for a,b in zip(left,right)]
        df=[100*(a["test_macro_f1"]-b["test_macro_f1"]) for a,b in zip(left,right)]
        lines.append(f"| {label} | {mean(ds):+.2f} | {sum(d>0 for d in ds)}/{ds.count(0)}/{sum(d<0 for d in ds)} | {mean(df):+.2f} | {mean(ds[3:]):+.2f} |")
    orbit,shuffle,count=[groups[mode,limit,0] for mode in ("orbit","shuffle","count")]
    pair("Orbit − Baseline",orbit,base)
    pair("Count − Baseline",count,base)
    pair("Orbit − Count",orbit,count)
    pair("Orbit − Shuffle",orbit,shuffle)
    pair("Shuffle − Baseline",shuffle,base)
    if limit != .2:
        pair("Orbit 入选上限 − 默认上限",orbit,groups["orbit",.2,0])
    if name=="chameleon":
        for offset in (0,1000,2000):
            pair(f"默认上限 Shuffle（偏移 {offset}）− Baseline",groups["shuffle",.2,offset],base)
    changed=[r["four_cycle"]["changed_nodes"] for r in shuffle]
    shifts=[r["four_cycle"]["mean_abs_hop_shift"] for r in orbit]
    lines+=["",f"入选上限下的 Shuffle 每次实际改变 {min(changed)}–{max(changed)} 个节点的分散度。"
            f"真实分散度对一跳权重的直接修正取绝对值后，平均为 {100*mean(shifts):.3f} 个百分点。"]
    if name=="cora":
        lines+=["","Cora 在 2,708 个节点上计算结构，十个固定划分的掩码均恰好覆盖最大连通分量的 2,485 个节点。"]
    if name in ("cornell","texas","wisconsin"):
        lines+=["","网页文本和超链接取自 [Geom-GCN 数据仓库](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/master/new_data)。"]
    check = root/"baseline_check"
    if (check/"choice.json").exists():
        choice=json.loads((check/"choice.json").read_text(encoding="utf8"))
        lines+=["","## 主干基线复核",""]
        if name=="cora":
            lines+=["沿用本地完整项目的 32 维配置与历史十划分，逐一核对划分哈希。"
                    f"历史 plain 同种子组均值为 {choice['historical_plain_seed42']:.2%}。"
                    "本次直接对照为重跑的 plainNodefuse_channel，C4 上限固定 0.2。"]
        else:
            lines+=["用无辅助主干的划分 0–2 验证集选配置。"
                    + "、".join(f"{k} → {v:.2%}" for k,v in choice["val"].items())
                    + f"。入选 {choice['selected']}。四环上限沿用前面的选择。"]
        if choice["selected"]=="reference32":
            paths=[check/f"final_{m}.json" for m in ("base","orbit","shuffle")]
            refs=[json.loads(p.read_text(encoding="utf8")) if p.exists() else [] for p in paths]
            if all(len(rr)==10 for rr in refs):
                for path, rr in zip(paths,refs):
                    assert [r["split_hash"] for r in rr]==choice["hashes"]
                    lines.append(f"- {rr[0]['mode']} 的 Accuracy 为 {mean(r['test_accuracy'] for r in rr):.2%}，"
                                 f"Macro-F1 为 {mean(r['test_macro_f1'] for r in rr):.2%}。[逐划分]({path.relative_to(root).as_posix()})")
                lines+=["","| 对照 | Accuracy 差 | 胜/平/负 | Macro-F1 差 | 后七划分 Accuracy 差 |",
                        "|---|---:|---:|---:|---:|"]
                pair("Orbit − Baseline",refs[1],refs[0])
                pair("Orbit − Shuffle",refs[1],refs[2])
                count_path=check/"final_count.json"
                if count_path.exists():
                    cr=json.loads(count_path.read_text(encoding="utf8"))
                    if len(cr)==10:
                        assert [r["split_hash"] for r in cr]==choice["hashes"]
                        pair("Count − Baseline",cr,refs[0])
                        pair("Orbit − Count",refs[1],cr)
                        lines+=["",f"同配置 Count 的 Accuracy 为 {mean(r['test_accuracy'] for r in cr):.2%}，"
                                f"Macro-F1 为 {mean(r['test_macro_f1'] for r in cr):.2%}。[逐划分](baseline_check/final_count.json)"]
    (root/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(name,*[f"{100*mean(r['test_accuracy'] for r in group):.2f}/{100*mean(r['test_macro_f1'] for r in group):.2f}" for group in (base,count,orbit,shuffle)],flush=True)


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        write_report(dataset)
