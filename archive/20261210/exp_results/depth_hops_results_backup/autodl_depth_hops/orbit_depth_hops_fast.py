"""Paired depth/hop study. Run with python -u orbit_depth_hops.py."""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

# The six-graph implementation includes cached input hops and factored orbit products.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "archive" / "pre_release"))
from config import HIDDEN27_QK, MODEL_SETTINGS
from data import load_graph, load_split
from models import GraphFusionModel
from models.layers import symmetric_adjacency
from models.orbit_operator import OrbitOperator, prepare_operator_inputs
from utils import accuracy, macro_f1, seed_everything, split_fingerprint


COMMON = [(1, 4), (1, 8), (1, 16), (2, 2), (2, 3), (2, 4), (3, 2), (3, 4)]
GRID = {
    "amazon-ratings": [(1, 16), (2, 8), (4, 4), (2, 4), (3, 2), (3, 1)],
    "pubmed": [(1, 6), (2, 3), (3, 2), (6, 1), (2, 2)],
    "chameleon": [(5, 1), *COMMON],
    "squirrel": [(3, 1), *COMMON],
    "photo": [(1, 3), (2, 2), (3, 1)],
    "wikics": [(1, 8), (2, 4), (4, 2), (4, 1)],
}
PRIORITIES = (("amazon-ratings",), ("pubmed",), ("chameleon", "squirrel"), ("photo", "wikics"))
MODES = ("baseline", "qk")
EPOCHS = 2000


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    try:
        tmp.replace(path)
    except PermissionError:  # A Windows file indexer can briefly hold the previous JSON.
        time.sleep(0.2)
        tmp.replace(path)


def make_model(data, cfg, bank, adjacency, cached):
    model = GraphFusionModel(data.num_features, data.num_classes, cfg, spectral=False,
                             fusion_mode="plainNodefuse_channel", cache_name=data.name)
    if bank is not None:
        width, multiplier = HIDDEN27_QK.get(data.name, (32, 1.0))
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


def fit(data, cfg, bank, adjacency, cached, masks, split):
    seed = 42 + split
    seed_everything(seed)
    model = make_model(data, cfg, bank, adjacency, cached)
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


def summarize(result):
    base, qk = (result[m] for m in MODES)
    row = {"layers": result["config"]["layers"], "hops": result["config"]["hops"]}
    for key, label in (("best_val_accuracy", "val"), ("test_accuracy", "acc"), ("test_macro_f1", "f1")):
        for mode in MODES:
            values = [100 * r[key] for r in result[mode]]
            if values:
                row[f"{mode}_{label}"] = mean(values)
                row[f"{mode}_{label}_sd"] = stdev(values) if len(values) > 1 else 0.0
        # Only calculate paired deltas when both modes have all 10 matching splits.
        if len(base) == 10 and len(qk) == 10:
            row[f"delta_{label}"] = row[f"qk_{label}"] - row[f"baseline_{label}"]
    if len(base) == 10 and len(qk) == 10:
        diff = [q["test_accuracy"] - b["test_accuracy"] for q, b in zip(qk, base)]
        row["wins_ties_losses"] = [sum(x > 0 for x in diff), diff.count(0), sum(x < 0 for x in diff)]
    return row


def run(name, output, device, modes=MODES, selected_configs=None):
    folder = output / name
    folder.mkdir(exist_ok=True)
    cfg = MODEL_SETTINGS[name]
    width, multiplier = HIDDEN27_QK.get(name, (32, 1.0))
    graph = load_graph(name, ROOT / "data")
    splits = [load_split(name, i, graph.num_nodes, ROOT / "data") for i in range(10)]
    hashes = [split_fingerprint(m) for m in splits]
    splits = [tuple(m.to(device) for m in masks) for masks in splits]
    data = graph.to(device)
    bank = None
    summary = []
    for layers, hops in GRID[name]:
        if selected_configs is not None and (layers, hops) not in selected_configs:
            continue
        setting = replace(cfg, layers=layers, hops=hops)
        path = folder / f"L{layers}_K{hops}.json"
        meta = dict(dataset=name, config=asdict(setting), width=width, orbit_lr_multiplier=multiplier,
                    max_epochs=EPOCHS, split_hashes=hashes)
        result = dict(**meta, baseline=[], qk=[])
        if path.exists():
            result = json.loads(path.read_text())
            if any(result[k] != v for k, v in meta.items()):
                raise ValueError(f"Settings changed for {path}")
        for i, masks in enumerate(splits):
            for mode in modes:
                rows = result[mode]
                if i < len(rows):
                    if (rows[i]["seed"], rows[i]["split"], rows[i]["split_hash"]) != (42+i, i, hashes[i]):
                        raise ValueError(f"Split mismatch in {path}")
                    continue
                if bank is None:
                    print(f"Preparing {name} on {device}", flush=True)
                    bank = prepare_operator_inputs(graph, output, "Hidden27", config=cfg)
                    if torch.is_tensor(bank.values):
                        bank.values = bank.values.float()
                    bank = bank.to(device)
                    adjacency = symmetric_adjacency(data.edge_index, data.num_nodes, data.x.dtype)
                    cached = [F.normalize(data.x, dim=1) if cfg.row_normalize_features else data.x]
                if cfg.cache_hops:
                    while len(cached) <= hops:
                        cached.append(torch.sparse.mm(adjacency, cached[-1]))
                row = fit(data, setting, bank if mode == "qk" else None, adjacency, cached, masks, i)
                rows.append(row)
                save(path, result)
                print(f"{name} L{layers} K{hops} [{i+1}/10] {mode} "
                      f"Acc {row['test_accuracy']:.2%} F1 {row['test_macro_f1']:.2%}", flush=True)
        r = summarize(result)
        summary.append(r)
        summary_name = "summary.json" if set(modes) == set(MODES) else f"summary_{modes[0]}.json"
        save(folder / summary_name, summary)
        if "baseline_acc" in r and "qk_acc" in r and "delta_acc" in r:
            print(f"{name} L{layers} K{hops} | Acc {r['baseline_acc']:.2f} -> {r['qk_acc']:.2f} "
                  f"({r['delta_acc']:+.2f} pp) | F1 {r['baseline_f1']:.2f} -> {r['qk_f1']:.2f} "
                  f"({r['delta_f1']:+.2f} pp) | W/T/L {r.get('wins_ties_losses', 'pending')}", flush=True)
        else:
            print(f"{name} L{layers} K{hops} | "
                  f"Baseline runs: {len(result['baseline'])}/10 | QK runs: {len(result['qk'])}/10 | "
                  f"QK Acc: {r.get('qk_acc', float('nan')):.2f} | QK F1: {r.get('qk_f1', float('nan')):.2f}",
                  flush=True)
    print(f"Completed {name}. Results: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priority", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--run", default="autodl_01", help="Same ID resumes, new ID starts fresh")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("both", "qk", "baseline"), default="both",
                        help="Run both models, QK-only search, or baseline-only confirmation")
    parser.add_argument("--config", action="append", default=[],
                        help="Optional L,K pair, e.g. --config 2,4. Can be repeated.")
    parser.add_argument("--dataset", choices=tuple(GRID),
                        help="Run one dataset only; useful for the final matched baseline.")
    args = parser.parse_args()
    modes = MODES if args.mode == "both" else (args.mode,)
    selected_configs = None
    if args.config:
        selected_configs = set()
        for item in args.config:
            try:
                layers, hops = (int(x.strip()) for x in item.split(","))
            except Exception as exc:
                raise ValueError(f"Invalid --config {item!r}; expected L,K such as 2,4") from exc
            selected_configs.add((layers, hops))
    torch.set_num_threads(1)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    env = dict(gpu=props.name, uuid=str(getattr(props, "uuid", "")), torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    output = ROOT / "exp_results" / "depth_hops" / args.run
    output.mkdir(parents=True, exist_ok=True)
    info = output / "environment.json"
    if info.exists() and json.loads(info.read_text()) != env:
        raise ValueError("GPU or software changed. Use a new --run ID.")
    save(info, env)
    print(output, env, flush=True)
    if args.dataset:
        run(args.dataset, output, device, modes=modes, selected_configs=selected_configs)
        torch.cuda.empty_cache()
    else:
        for priority in sorted(set(args.priority)):
            for name in PRIORITIES[priority - 1]:
                run(name, output, device, modes=modes, selected_configs=selected_configs)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
