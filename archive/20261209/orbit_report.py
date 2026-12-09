"""Summarize complete ten-split groups. Incomplete groups never enter the tables."""
from collections import Counter
from statistics import mean, stdev

from orbit_baseline import GRAPHS, OUT, PREVIOUS, load_baseline, read
from orbit_experiment import MODES

TITLES = dict(base="IGNN", count="四环计数（已有记录）", selected="验证集选关系", shuffle="入选关系同度打乱",
              role="仅角色相似", open2="开放二跳", pooled="四环与菱形合并", c4diag="四环对角",
              diamond="菱形对角", separate="四环与菱形分开")


def avg(rows, key):
    return 100 * mean(r[key] for r in rows)


def pm(rows, key):
    return f"{avg(rows,key):.2f} ± {100*stdev(r[key] for r in rows):.2f}"


def paired(rows, ref, key="test_accuracy"):
    return [100*(x[key]-b[key]) for x,b in zip(rows, ref)]


def change(diffs):
    x = mean(diffs)
    return "0.00" if abs(x) < .005 else f"{x:+.2f}"


def signs(diffs):
    return "/".join(map(str, (sum(d>0 for d in diffs), sum(d==0 for d in diffs), sum(d<0 for d in diffs))))


def probe_report(name, dest):
    stats, alone, frozen, choice = [read(dest/f"{k}.json") for k in ("structure","standalone","frozen","selection")]
    def gain(k):
        return mean(b["ce"]-v["ce"] for b,v in zip(frozen["H"], frozen[k]))
    lines = [f"# {name.title()} 结构分析", "",
             "前四项分类指标来自 10 个固定划分的线性分类器，单位为 %。每种轨道先取正 OPMI，再用截断 SVD 得到 5 维表示。"
             "后四列为相对冻结主干线性探针的平均验证交叉熵下降量，正数代表改善。E 为嵌入，raw 为原始计数传播，P 为正 OPMI 传播，S 为角色相似传播。", "",
             "|关系|非零项|覆盖率 %|度数相关|验证 Acc|测试 Acc|测试 F1|测试宏 AUC|E|raw|P|S|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ["degree","gdv","shells","A2","all",*stats]:
        t = [r["test"] for r in alone[k]]
        v = [r["val"] for r in alone[k]]
        auc = mean(mean(r["auc"]) for r in t)*100
        fields = [k]
        if k in stats:
            r = stats[k]
            fields += [str(r["nnz"]), f'{100*r["coverage"]:.1f}', f'{r["degree_rho"]:.3f}' if r["degree_rho"] is not None else "—"]
        else:
            fields += ["—"]*3
        fields += [f'{avg(v,"accuracy"):.2f}', f'{avg(t,"accuracy"):.2f}', f'{avg(t,"f1"):.2f}', f"{auc:.2f}"]
        fields += [f"{gain(p+':'+k):+.5f}" if p+":"+k in frozen else "—" for p in ("E","raw","P","S")]
        lines.append("|" + "|".join(fields) + "|")
    freq = Counter(k for s in choice for k in s["selected"])
    lines += ["", "## 各划分按验证交叉熵选出的关系", "",
              "，".join(f"{k} × {n}" for k,n in freq.most_common()), "",
              "|划分|入选关系|直接关系增益|角色相似增益|", "|---|---|---:|---:|"]
    for s in choice:
        lines.append(f'|{s["split"]}|{", ".join(s["selected"]) or "沿用主干"}|{s["gain"][s["direct"]]:+.5f}|{s["gain"][s["role"]]:+.5f}|')
    lines += ["", "shells 使用一、二跳邻域的度数分位数和规模。all 为拼接全部轨道的 140 维表示。"
              "具体类别的 AUC 见 [standalone.json](standalone.json)，逐划分探针见 [frozen.json](frozen.json)。"]
    (dest/"probes.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def report():
    lines = ["# IGNN 轨道结构辅助实验", "",
             "三张图使用仓库的 10 个固定划分，主实验种子 42 至 51，最多 2,000 轮，沿用原始早停。"
             "每个划分按验证准确率选择检查点，测试集仅评估选中的检查点。表格给出均值和划分间样本标准差，差值单位为百分点。"
             "本表仅汇总已完成全部划分的实验组。", "",
             "各划分从冻结主干的验证交叉熵中分别选一项直接关系和一项角色相似关系，仅保留改善项。"
             "直接关系比较原始频数与正 OPMI 两种行归一化权重，角色相似关系取正 OPMI 行余弦相似度的前 32 个非自身邻居。"
             "辅助项复用末层自身通道，系数从零开始，节点修正范数上限为基线融合表示的 10%。"
             "同度打乱在相同原图度数内同步置换关系矩阵的两端。", ""]
    for name in GRAPHS:
        dest = OUT / name
        if not (dest/"selection.json").exists():
            continue
        probe_report(name, dest)
        lines += [f"## {name.title()}", "", f"[28 种轨道的结构指标与冻结主干增益]({name}/probes.md)", ""]
        for seed in (42,1042):
            if seed == 1042 and not (dest/"selected_1042.json").exists():
                continue
            lines += [f"### 种子 {seed} 至 {seed+9}", "",
                      "|方法|Accuracy %|Macro-F1 %|ΔAcc|ΔF1|划分胜/平/负|平均修正 %|",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            base = load_baseline(name, seed)
            groups = {}
            for mode in ("base","count",*MODES):
                suffix = "" if seed==42 else "_1042"
                path = dest / f"{mode}{suffix}.json"
                if mode == "base":
                    rows = base
                elif mode == "count":
                    rows = read(PREVIOUS/name/f"test_count_{seed}_0.2.json")
                elif path.exists():
                    rows = read(path)
                else:
                    continue
                if len(rows)!=10:
                    continue
                assert all(all(r[k]==b[k] for k in ("split_hash","config","seed","split")) for r,b in zip(rows,base))
                groups[mode] = rows
                d = paired(rows,base)
                f = paired(rows,base,"test_macro_f1")
                ratio = f'{avg(rows,"mean_ratio"):.3f}' if "mean_ratio" in rows[0] else "—"
                lines.append(f'|{TITLES[mode]}|{pm(rows,"test_accuracy")}|{pm(rows,"test_macro_f1")}|{change(d)}|{change(f)}|{signs(d)}|{ratio}|')
            for x,y in (("selected","shuffle"),("separate","pooled")):
                if x in groups and y in groups:
                    d = paired(groups[x],groups[y])
                    f = paired(groups[x],groups[y],"test_macro_f1")
                    lines += ["", f"{TITLES[x]}相对{TITLES[y]}的 Accuracy 变化为 {change(d)} 个百分点，Macro-F1 变化为 {change(f)} 个百分点。"]
            lines.append("")
    lines += ["## 运行与复用", "",
              "基线和四环计数读取仓库已有的逐划分结果。默认复用本地的 30 份隐藏表示。"
              "如在全新工作区缺少隐藏表示，只有冻结探针需要执行 `python -B orbit_baseline.py --prepare-hidden` 补齐缺失项。"
              "已有选择文件时，可直接运行新方案或汇总结果。以下命令在仓库根目录执行。", "",
              "```powershell", "$env:MKL_THREADING_LAYER='SEQUENTIAL'",
              "$env:OMP_NUM_THREADS='1'", "$env:MKL_NUM_THREADS='1'", "$env:OPENBLAS_NUM_THREADS='1'",
              "python -B orbit_prepare.py", "python -B orbit_probe.py",
              "python -B orbit_experiment.py chameleon actor squirrel",
              "python -B orbit_report.py", "```", "",
              "每组训练按划分保存并支持续跑。对新方法请使用独立结果名称，避免读取其他方案的缓存。"
              "辅助关系未改善冻结探针验证交叉熵时，入选方案及对应打乱对照直接沿用该划分的基线。"
              "同一张图上的多个固定划分存在节点重叠，单组种子的微小差异应谨慎解读。"]
    (OUT/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(v for v in lines if v.startswith(("## ", "|IGNN", "|验证", "|入选", "|仅角色","|开放","|四环与","|菱形","|四环对角"))))


if __name__ == "__main__":
    report()
