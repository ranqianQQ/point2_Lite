"""Paired fixed-split C4 replication on the three original backbones."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit import FourCycleCounts
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint

BASE = "plainNodefuse_channel"
SUFFIX = dict(base="", count="_C4Count", orbit="_C4Orbit", shuffle="_C4Shuffle", count_shuffle="_C4Count")
DATASETS = ("chameleon", "actor", "squirrel")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def permute_counts(model, counts, seed):
    rng = np.random.default_rng(seed)
    order = np.arange(len(counts.degree), dtype=np.int64)
    eligible = 0
    for degree in np.unique(counts.degree):
        nodes = np.flatnonzero(counts.degree == degree)
        if np.ptp(counts.cycles[nodes]):
            eligible += len(nodes)
            order[nodes] = rng.permutation(nodes)
    bias = model.blocks[-1].mixer.base.orbit_bias
    bias.features.copy_(bias.features[torch.as_tensor(order, device=bias.features.device)])
    bias.metadata.update(shuffle_seed=seed, eligible_nodes=eligible,
                         changed_nodes=int(np.count_nonzero(counts.cycles != counts.cycles[order])))


def run(name, repeat_control_only=False):
    if not torch.cuda.is_available():
        raise RuntimeError("This replication uses the CUDA backbone.")
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    data = load_graph(name)
    counts = FourCycleCounts.from_edges(data.edge_index, data.num_nodes)
    data = data.to("cuda:0")
    config = MODEL_SETTINGS[name]
    masks = [tuple(m.cuda() for m in load_split(name, i, data.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    save(dest/"graph.json", dict(nodes=data.num_nodes,edges=int(counts.degree.sum()//2),
         cycles=int(counts.cycles.sum()//4), covered=int(np.count_nonzero(counts.cycles)),config=str(config)))

    def group(mode, seed_base=42, limit=.2, splits=range(10), validate=False):
        path = dest / f"{'val' if validate else 'test'}_{mode}_{seed_base}_{limit:g}.json"
        rows = read(path) if path.exists() else []
        imported = {}
        src = None
        if name != "squirrel" and seed_base == 42 and mode != "count_shuffle":
            if limit == .2:
                variant = BASE + SUFFIX[mode]
                parent = ROOT/"exp_results/c4_orbit_20261201"/name/f"{name}_{variant}"
                src, = parent.glob("backbone*.json")
                old = read(src)["records"]
                assert all(r["variant"] == variant and "final_test_only=True" in r["args"] for r in old)
                imported = {r["split"]:r for r in old}
            elif name == "chameleon" and mode == "count" and limit == .1:
                src = ROOT/"exp_results/c4_small_20261202/chameleon/final_count_0.1_0.json"
                imported = {r["split"]:r for r in read(src)}

        def verify(r, i):
            assert (r["dataset"], r["split"], r["seed"], r["split_hash"], r["config"]) == (
                name, i, seed_base+i, hashes[i], str(config))
            assert "best_test_accuracy" not in r
            if mode != "base":
                diag = r["four_cycle"]
                assert diag["bias_limit"] == limit and diag["chordless_cycles"] == int(counts.cycles.sum()//4)
        assert len(rows) <= len(splits)
        for i,r in zip(splits,rows):
            verify(r,i)
            assert r["mode"]==mode
        for i in list(splits)[len(rows):]:
            seed = seed_base+i
            if i in imported:
                r = dict(imported[i])
                verify(r,i)
                r["source"] = src.relative_to(ROOT).as_posix()
            else:
                seed_everything(seed)
                model = build_variant(name,data,"cuda:0",BASE+SUFFIX[mode],config=config,
                                      orbit_counts=counts,seed=seed,c4_limit=limit)
                if mode == "count_shuffle":
                    permute_counts(model,counts,seed)
                r = fit(model,data,masks[i],seed,2000,evaluate_test=not validate,final_test_only=True)
                r.update(dataset=name,split=i,seed=seed,split_hash=hashes[i],config=str(config),source="new")
            if validate:
                r.pop("test_accuracy",None)
                r.pop("test_macro_f1",None)
            r["mode"] = mode
            verify(r,i)
            rows.append(r)
            save(path,rows)
            print(name,path.stem,i,flush=True)
        return rows

    if repeat_control_only:
        group("count_shuffle",seed_base=1042)
        return
    for mode in SUFFIX:
        group(mode)
    for mode in ("base","count","count_shuffle"):
        group(mode,seed_base=1042)
    primary = read(dest/"test_count_42_0.2.json")
    candidates = {.2:primary[:3]}
    for limit in (.1,.4):
        candidates[limit] = group("count",limit=limit,splits=range(3),validate=True)
    def val_score(rows):
        return mean(round(r["best_val_accuracy"]*int(masks[i][1].sum()))/int(masks[i][1].sum())
                    for i,r in enumerate(rows))
    scores = {limit:val_score(rr) for limit,rr in candidates.items()}
    selected = max(scores,key=scores.get)
    save(dest/"selection.json",dict(scores=scores,selected=selected,pilot_splits=[0,1,2],eval_splits=list(range(3,10))))
    if selected != .2:
        group("count",limit=selected,splits=range(3,10))
    print("DONE",name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",nargs="+",choices=DATASETS)
    p.add_argument("--repeat-control-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        run(dataset,args.repeat_control_only)
