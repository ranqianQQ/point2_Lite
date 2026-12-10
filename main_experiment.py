"""Hidden27-QK main experiments. Run python -u main_experiment.py on AutoDL."""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

# Use the same multi-hop implementation as the depth study, including PubMed's
# cached input hops and Photo's memory-bounded graphlet products.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "archive" / "pre_release"))
from config import MODEL_SETTINGS
from data import load_graph, load_split
from models import GraphFusionModel
from models.layers import symmetric_adjacency
from models.orbit_operator import OrbitOperator, prepare_operator_inputs
from utils import accuracy, macro_f1, seed_everything, split_fingerprint

# L, K, projection widths, auxiliary LR multipliers. Start with the center pair.
PLAN = {
    "roman-empire": (5, 1, (16, 32, 64), (0.5, 1, 1.5)),
    "chameleon":    (5, 1, (32, 64, 128), (1, 2, 3)),
    "squirrel":     (2, 4, (32, 64, 128), (1, 2, 3)),
    "photo":        (2, 2, (16, 32, 64), (0.5, 1, 2)),
    "pubmed":       (1, 6, (16, 32, 64), (0.5, 1, 2)),
}
EPOCHS = 2000
RESULTS = ROOT / "exp_results"


def candidates(name, full):
    _, _, widths, rates = PLAN[name]
    w, lr = widths[1], rates[1]
    pairs = [(w, lr), (widths[0], lr), (widths[2], lr), (w, rates[0]), (w, rates[2])]
    if name == "chameleon":
        pairs.append((32, 1))
    if full:
        pairs.extend(product(widths, rates))
    return list(dict.fromkeys(pairs))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    try:
        tmp.replace(path)
    except PermissionError:  # A Windows file indexer can briefly hold the previous JSON.
        time.sleep(0.2)
        tmp.replace(path)


def make_model(data, cfg, bank, adjacency, cached, pair):
    model = GraphFusionModel(data.num_features, data.num_classes, cfg, spectral=False,
                             fusion_mode="plainNodefuse_channel", cache_name=data.name)
    if pair:
        width, multiplier = pair
        model.orbit_operator = OrbitOperator(bank, cfg.hidden_channels, "Hidden27",
                                             width=width, input_dim=cfg.hidden_channels)
        model.orbit_lr_multiplier = multiplier
    # Share fixed graph products within this run. Later layers always use live features.
    model._adjacency_key = (data.edge_index.data_ptr(), str(data.x.device), data.num_nodes, data.x.dtype)
    model._cached_adjacency = adjacency
    if cfg.cache_hops:
        block = model.blocks[0]
        block._cache_key = (data.x.data_ptr(), str(data.x.device), data.num_nodes)
        block._cached_inputs = cached[:cfg.hops + 1]
    return model.to(data.x.device)


def fit(data, cfg, bank, adjacency, cached, masks, split, pair):
    seed = 42 + split
    seed_everything(seed)
    model = make_model(data, cfg, bank, adjacency, cached, pair)
    optimizer = model.make_optimizer()
    seed_everything(seed)
    train, valid, test = masks
    best, best_epoch = -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model.logits(data.edge_index, data.x)
        loss = F.cross_entropy(logits[train], data.y[train])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{data.name} split {split}, epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model.logits(data.edge_index, data.x)
            score = accuracy(logits, data.y, valid)
        if score >= best:
            best, best_epoch, best_logits = score, epoch, logits
        if epoch - best_epoch >= cfg.patience:
            break
    return dict(split=split, seed=seed, split_hash=split_fingerprint(masks),
                epochs=epoch, best_epoch=best_epoch, best_val_accuracy=best,
                test_accuracy=accuracy(best_logits, data.y, test),
                test_macro_f1=macro_f1(best_logits, data.y, test))


def previous_baseline(name, cfg):
    if name in ("roman-empire", "chameleon"):
        folder = RESULTS / "Hidden27_results_20261209_064449/exp_results/orbit_hidden27_tune_fresh/runs" / name / "baseline"
        rows = [json.loads((folder / f"{i}.json").read_text()) for i in range(10)]
        if any(r["config"] != str(cfg) or r["max_epochs"] != EPOCHS or
               r["mode"] != "base" or r["dataset"] != name for r in rows):
            raise ValueError(f"Different reference configuration for {name}")
        return "20261209", rows
    if name == "pubmed":
        path = RESULTS / "26_11_26/pubmed_plainNodefuse_channel/backbone20-59-59.json"
        rows = json.loads(path.read_text())["records"]
        if any((r["dataset"], r["variant"], r["layers"], r["hops"]) !=
               (name, "plainNodefuse_channel", cfg.layers, cfg.hops) for r in rows):
            raise ValueError("Different PubMed reference")
        return "20261126", rows
    return "current", []


def summary(key, rows):
    item = {"setting": key}
    for label, metric in (("val", "best_val_accuracy"), ("acc", "test_accuracy"), ("f1", "test_macro_f1")):
        if all(metric in r for r in rows):
            scores = [100 * r[metric] for r in rows]
            item[label] = mean(scores)
            item[label + "_sd"] = stdev(scores)
    return item


def report(output):
    for mode, filename in (("validation", "main.md"), ("test_max", "exploratory.md")):
        lines = ["# " + ("Validation-selected results" if mode == "validation" else
                         "Exploratory test maxima (test used for selection)"),
                 "", "Mean ± sample SD (%), 10 splits. Baseline source indicates the batch.",
                 "", "|Dataset|L×K|QK setting|Val|Test Acc|Macro-F1|Base Acc|Base F1|Base source|",
                 "|---|---|---|---:|---:|---:|---:|---:|---|"]
        for name in PLAN:
            path = output / name / "selection.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            q, b = result[mode], result["baseline"]
            def pm(r, key):
                return f"{r[key]:.2f} ± {r[key+'_sd']:.2f}" if key in r else "—"
            lines.append(f"|{name}|{result['layers']}×{result['hops']}|{q['setting']}|{q['val']:.2f}|"
                         f"{pm(q,'acc')}|{pm(q,'f1')}|{pm(b,'acc')}|{pm(b,'f1')}|{result['source']}|")
        (output / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(name, output, device, args):
    layers, hops, _, _ = PLAN[name]
    cfg = replace(MODEL_SETTINGS[name], layers=layers, hops=hops)
    folder = output / name
    folder.mkdir(exist_ok=True)
    graph = load_graph(name, ROOT / "data")
    masks = [load_split(name, i, graph.num_nodes, ROOT / "data") for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    masks = [tuple(t.to(device) for t in m) for m in masks]
    source, reference = ("current", []) if args.fresh_baselines else previous_baseline(name, cfg)
    data = graph.to(device)
    adjacency = symmetric_adjacency(data.edge_index, data.num_nodes, data.x.dtype)
    cached = [F.normalize(data.x, dim=1) if cfg.row_normalize_features else data.x]
    if cfg.cache_hops:
        for _ in range(hops):
            cached.append(torch.sparse.mm(adjacency, cached[-1]))
    bank = None
    trials = []
    for pair in [None, *candidates(name, args.full_grid)]:
        key = f"w{pair[0]}_lr{pair[1]:g}" if pair else "baseline"
        path = folder / f"{key}.json"
        meta = dict(dataset=name, config=asdict(cfg), max_epochs=EPOCHS, source="current" if pair else source,
                    orbit_dim=pair[0] if pair else None, lr_multiplier=pair[1] if pair else None)
        result = dict(**meta, records=[] if pair else reference)
        if path.exists():
            result = json.loads(path.read_text())
            if any(result[k] != v for k, v in meta.items()):
                raise ValueError(f"Configuration changed: {path}")
        rows = result["records"]
        if len(rows) > 10 or (meta["source"] != "current" and len(rows) != 10):
            raise ValueError(f"Unexpected split count: {path}")
        for i, r in enumerate(rows):
            if (r["split"], r["seed"], r["split_hash"]) != (i, 42+i, hashes[i]):
                raise ValueError(f"Split mismatch: {path}")
        if pair and bank is None and len(rows) < 10:
            bank = prepare_operator_inputs(graph, output, "Hidden27", config=cfg)
            if torch.is_tensor(bank.values):
                bank.values = bank.values.float()
            bank = bank.to(device)
        for i in range(len(rows), 10):
            row = fit(data, cfg, bank, adjacency, cached, masks[i], i, pair)
            rows.append(row)
            save(path, result)
            print(f"{name} {key} [{i+1}/10] val={row['best_val_accuracy']:.2%}", flush=True)
        if not path.exists():
            save(path, result)
        item = summary(key, rows)
        if pair:
            trials.append(item)
        else:
            base = item
        print(f"{name} {key} completed, val={item['val']:.3f}", flush=True)

    # Exact ties keep the earlier candidate, starting with the preset.
    selected = max(trials, key=lambda t: t["val"])
    peak = max(trials, key=lambda t: t["acc"])
    save(folder / "selection.json", dict(layers=layers, hops=hops, source=source, baseline=base,
         validation=selected, test_max=peak, trials=sorted(trials, key=lambda t: -t["acc"])))
    report(output)
    for label, r in (("Validation-selected", selected), ("Exploratory", peak)):
        print(f"{name} {label} {r['setting']}  Acc {r['acc']:.2f} ± {r['acc_sd']:.2f}  "
              f"F1 {r['f1']:.2f} ± {r['f1_sd']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=PLAN, default=list(PLAN))
    parser.add_argument("--run", default="main_01", help="Same ID resumes a run")
    parser.add_argument("--full-grid", action="store_true", help="All nine pairs per dataset")
    parser.add_argument("--fresh-baselines", action="store_true", help="Train all baselines in this run")
    parser.add_argument("--plan", action="store_true", help="Print settings without training")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.datasets))
    for n in names:
        print(n, PLAN[n][:2], candidates(n, args.full_grid), flush=True)
    if args.plan:
        return
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    output = RESULTS / "main_qk" / args.run
    output.mkdir(parents=True, exist_ok=True)
    info = output / "environment.json"
    env = dict(gpu=props.name, uuid=str(getattr(props, "uuid", "")), torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               fresh_baselines=args.fresh_baselines, full_grid=args.full_grid)
    if info.exists() and json.loads(info.read_text()) != env:
        raise ValueError("Environment or protocol changed. Choose another --run ID.")
    save(info, env)
    print(output, env, flush=True)
    for n in names:
        run(n, output, device, args)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
