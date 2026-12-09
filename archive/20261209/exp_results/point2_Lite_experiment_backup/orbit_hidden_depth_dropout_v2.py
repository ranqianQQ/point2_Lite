"""AutoDL: python -u orbit_hidden_depth.py. Paired depth study, one hop per layer."""
import argparse
from dataclasses import replace
from statistics import mean

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit_operator import prepare_operator_inputs
from orbit_baseline import BASE, ROOT, read, save
from orbit_operator_report import KEYS, changes, diff, pm, signs
from train_backbone import TOPOLOGY_CACHE, build_variant, fit
from utils import seed_everything, split_fingerprint

NAMES = ("actor", "blogcatalog", "flickr")
DEPTHS = (2, 3, 5)
RESULTS = ROOT / "exp_results"
# OUT = RESULTS / "orbit_hidden27_depth"
OUT = RESULTS / "orbit_hidden27_depth_dropout_v2"
VARIANTS = {"Baseline": BASE, "Hidden27": BASE + "_OrbitHidden27"}


def one_layer(name):
    """Reuse the original AutoDL output or its extracted local copy. Never train L=1."""
    if name == "blogcatalog":
        return {mode: [] for mode in VARIANTS}
    folder = "orbit_hidden27_20261208"
    roots = (RESULTS / folder, RESULTS / "orbit_hidden27_results" / "exp_results" / folder,
             RESULTS / "orbit_hidden27_results_20261208" / folder)
    paths = {}
    for mode in VARIANTS:
        paths[mode] = next((r / name / f"{mode}.json" for r in roots
                            if (r / name / f"{mode}.json").exists()), None)
    if name == "actor":
        paths["Baseline"] = RESULTS / "c4_three_graphs_20261202/actor/test_base_42_0.2.json"
    return {mode: read(p) if p and p.exists() else [] for mode, p in paths.items()}


def records(name, depth):
    if depth == 1:
        return one_layer(name)
    folder = OUT / name / f"layers_{depth}"
    return {m: read(folder / f"{m}.json") if (folder / f"{m}.json").exists() else []
            for m in VARIANTS}


def validate(name, config, groups, hashes):
    for mode, rows in groups.items():
        if len(rows) > 10:
            raise ValueError(f"Too many records for {name} {mode}")
        for i, r in enumerate(rows):
            variant = BASE if r.get("mode") == "base" else r.get("variant")
            if ((r["dataset"], variant, r["split"], r["seed"], r["split_hash"])
                    != (name, VARIANTS[mode], i, 42+i, hashes[i])
                    or r.get("max_epochs", 2000) != 2000
                    or (mode == "Hidden27" and r.get("input_stage") != "hidden")):
                raise ValueError(f"Incompatible {name} L={config.layers} {mode} split {i}")


def report(name, hashes):
    original = one_layer(name)
    lines = [f"# {name} | 1 hop per layer, seeds 42-51", "",
             "Validation-selected test scores (%), mean ± sample SD. Deltas in percentage points.",
             "L=1 is read only when the original records are present. W/T/L compares the same depth.",
             "", "|Layers|Base Acc|Hidden Acc|ΔAcc|W/T/L|Base F1|Hidden F1|ΔF1|Hidden Acc − L1 base|Base val Acc|Hidden val Acc|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for depth in (1, *DEPTHS):
        pairs = original if depth == 1 else records(name, depth)
        validate(name, replace(MODEL_SETTINGS[name], layers=depth), pairs, hashes)
        base, hidden = pairs["Baseline"], pairs["Hidden27"]
        if len(base) != 10 or len(hidden) != 10:
            continue
        acc, f1 = [changes(hidden, base, k) for k in KEYS]
        l1 = original["Baseline"]
        cross = diff(changes(hidden, l1, KEYS[0])) if len(l1) == 10 else "—"
        vals = [f"{100*mean(r['best_val_accuracy'] for r in rows):.2f}" for rows in (base, hidden)]
        lines.append(f"|{depth}|{pm(base, KEYS[0])}|{pm(hidden, KEYS[0])}|{diff(acc)}|{signs(acc)}|"
                     f"{pm(base, KEYS[1])}|{pm(hidden, KEYS[1])}|{diff(f1)}|{cross}|{vals[0]}|{vals[1]}|")
    print("\n".join(lines), flush=True)
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def run(name, depths, report_only):
    graph = load_graph(name)
    masks = [load_split(name, i, graph.num_nodes) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    if report_only:
        report(name, hashes)
        return
    device = torch.device("cuda:0")
    data = graph.to(device)
    bank = None
    for depth in depths:
        config = replace(MODEL_SETTINGS[name], layers=depth)
        assert config.hops == 1
        groups = records(name, depth)
        validate(name, config, groups, hashes)
        for mode, variant in VARIANTS.items():
            rows = groups[mode]
            path = OUT / name / f"layers_{depth}" / f"{mode}.json"
            print(f"{name} L={depth} {mode}: {len(rows)}/10 saved", flush=True)
            if mode == "Hidden27" and len(rows) < 10 and bank is None:
                print(f"{name}: preparing 27 operators once for all depths", flush=True)
                bank = prepare_operator_inputs(graph, TOPOLOGY_CACHE, "Hidden27", config=config)
                # SciPy can promote stacked sparse blocks with empty relations to float64.
                if torch.is_tensor(bank.values):
                    bank.values = bank.values.to(dtype=graph.x.dtype)
                bank = bank.to(device)
            for i in range(len(rows), 10):
                seed = 42 + i
                seed_everything(seed)
                model = build_variant(name, data, device, variant, config=config, seed=seed,
                                      operator_inputs=bank if mode == "Hidden27" else None)
                split = tuple(m.to(device) for m in masks[i])
                row = fit(model, data, split, seed, 2000, final_test_only=True)
                row.update(dataset=name, variant=variant, config=str(config), layers=depth, hops=1,
                           split=i, split_hash=hashes[i], seed=seed, max_epochs=2000,
                           parameters=sum(p.numel() for p in model.parameters()))
                if mode == "Hidden27":
                    row["input_stage"] = model.orbit_operator.stage
                    assert row["input_stage"] == "hidden"
                rows.append(row)
                save(path, rows)
                print(f"{name} L={depth} {mode} {i+1}/10 | epoch {row['best_epoch']} | "
                      f"Acc {row['test_accuracy']:.2%} | F1 {row['test_macro_f1']:.2%}", flush=True)
                del model
        report(name, hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--layers", nargs="+", type=int, choices=DEPTHS, default=DEPTHS)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        run(dataset, args.layers, args.report_only)
        torch.cuda.empty_cache()
