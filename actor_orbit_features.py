"""Run five feature variants on ten fixed splits for Actor or Chameleon."""
import argparse
import contextlib
import io
from statistics import mean, stdev

import numpy as np
import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit_features import attach_features, scale_structure
from orbit_baseline import BASE, CACHE, ROOT, load_baseline, read, save
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint

MODES = ("OrbitFull", "OrbitConcat", "GDV", "OrbitSelf", "OrbitGate")


def output_dir(name):
    return ROOT / "exp_results" / f"{name}_orbit_features_20261207"


def run(name="actor"):
    refs = load_baseline(name)
    data = load_graph(name).to("cuda:0")
    with np.load(CACHE / name / "embeddings.npz") as archive:
        gdv, orbit = [torch.as_tensor(archive[k], device=data.x.device, dtype=data.x.dtype)
                      for k in ("gdv", "all")]
    if gdv.shape != (data.num_nodes, 15) or orbit.shape != (data.num_nodes, 140):
        raise ValueError(f"Unexpected {name} orbit cache shape")
    full = torch.cat((gdv, orbit), dim=1)
    masks = [tuple(m.to(data.x.device) for m in load_split(name, i, data.num_nodes))
             for i in range(10)]
    if any(split_fingerprint(m) != r["split_hash"] for m, r in zip(masks, refs)):
        raise ValueError(f"{name} baseline split mismatch")
    print(name, "reusing 10 reference splits, cached GDV and all 28 orbit embeddings", flush=True)
    for mode in MODES:
        path = output_dir(name) / (mode + ".json")
        rows = read(path) if path.exists() else []
        raw = {"GDV": gdv, "OrbitFull": full}.get(mode, orbit)
        for i in range(len(rows), 10):
            seed = refs[i]["seed"]
            seed_everything(seed)
            model = build_variant(name, data, data.x.device, BASE)
            structure = scale_structure(data.x, raw, masks[i][0])
            inputs = attach_features(model, data, structure, mode)
            with contextlib.redirect_stdout(io.StringIO()):
                result = fit(model, inputs, masks[i], seed, 2000, final_test_only=True)
            if mode == "OrbitGate":
                # fit labels all optional hop-logit diagnostics as four_cycle.
                result["orbit_gate"] = result.pop("four_cycle")
            result.update(dataset=name, variant=f"{BASE}_{mode}", split=i, seed=seed,
                          split_hash=split_fingerprint(masks[i]), config=str(MODEL_SETTINGS[name]),
                          structure_width=raw.size(1), parameters=sum(p.numel() for p in model.parameters()),
                          scaling="train_zscore_match_attribute_rms", max_epochs=2000)
            rows.append(result)
            save(path, rows)
            print(mode, i, result["epochs"], round(result["training_seconds"], 1), flush=True)
            del model, inputs, structure
        print("COMPLETE", mode, *(round(100*mean(r[k] for r in rows), 3)
                                 for k in ("test_accuracy", "test_macro_f1")), flush=True)


def report(name="actor"):
    refs = load_baseline(name)
    out = output_dir(name)
    groups = {"Baseline": refs, **{m: read(out / (m + ".json")) for m in MODES}}
    lines = [f"# {name.title()} 全量轨道特征实验", "",
             f"使用本地 {name.title()} 的 10 个固定划分，种子 42–51。沿用原始配置，最多 2,000 轮，早停耐心值 {MODEL_SETTINGS[name].patience}。"
             "用验证准确率选检查点，仅在选中的检查点评估测试集。"
             f"基线复用[逐划分记录](../c4_three_graphs_20261202/{name}/test_base_42_0.2.json)。", "",
             "均值和样本标准差以 % 表示，差值为相对基线的百分点变化，胜平负按相同划分的测试准确率统计。", "",
             "|方案|维数|Accuracy|ΔAcc|Macro-F1|ΔF1|胜/平/负|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    details = []
    for mode, rows in groups.items():
        if len(rows) != 10 or any(
            any(row[k] != ref[k] for k in ("dataset", "split", "seed", "split_hash", "config"))
            for row, ref in zip(rows, refs)
        ):
            raise ValueError(f"Incomplete or unpaired records for {mode}")
        title = mode if mode == "Baseline" else f"[{mode}]({mode}.json)"
        fields = [title, str(rows[0].get("structure_width", 0))]
        changes = []
        for key in ("test_accuracy", "test_macro_f1"):
            values = [row[key]*100 for row in rows]
            delta = [100*(row[key]-ref[key]) for row,ref in zip(rows,refs)]
            fields.extend([f"{mean(values):.2f} ± {stdev(values):.2f}", f"{mean(delta):+.2f}"])
            changes.append(delta)
        d = changes[0]
        fields.append(f"{sum(v>0 for v in d)}/{sum(v==0 for v in d)}/{sum(v<0 for v in d)}")
        lines.append("|"+"|".join(fields)+"|")
        if mode != "Baseline":
            details.append((mode, *changes))
    print("\n".join(lines))
    lines += ["", "## 结构输入与对照", "",
              "- GDV 使用 15 个轨道计数的 log(1+x)。OrbitConcat 拼接全部 28 种轨道的正 OPMI 截断 SVD 嵌入，每种 5 维。OrbitFull 同时拼接两者。",
              "- 前三种方案中，自身和邻居通道都接受增强输入。OrbitSelf 仅在第一层自身通道注入结构信息，OrbitGate 在最后一层用 140 维结构经 32 维隐藏层生成两个 Hop 分数偏移，输出层从零初始化。",
              "- 原始属性保持不变。每个划分只用训练节点估计结构特征各列的均值、标准差及整体缩放比例，使两组输入的行向量均方根范数相同。共享参数沿用相同种子的初始化。", "",
              "## 逐划分变化", "",
              "每格为 ΔAccuracy / ΔMacro-F1，单位为百分点。", "",
              "|划分|"+"|".join(m for m,_,_ in details)+"|",
              "|---|"+"---:|"*len(details)]
    for i in range(10):
        lines.append(f"|{i}|"+"|".join(f"{a[i]:+.2f} / {f[i]:+.2f}" for _,a,f in details)+"|")
    lines += ["", "## 复用", "",
              f"在仓库根目录运行 `python -B actor_orbit_features.py --dataset {name}` 可从已保存的划分续跑。"
              f"运行 `python -B actor_orbit_features.py --dataset {name} --report-only` 只汇总已有结果。"
              f"训练使用本地 `topology_cache/orbit_relations_v1/{name}/embeddings.npz`。"]
    (out / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("actor", "chameleon"), default="actor")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        torch.set_num_threads(1)
        run(args.dataset)
    report(args.dataset)
