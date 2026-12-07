"""Reproduce the small-graph C4 study and the Chameleon sensitivity analysis."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit import FourCycleCounts
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint

OUT = Path(__file__).resolve().parent
BASE = "plainNodefuse_channel"
SUFFIX = {"base": "", "count": "_C4Count", "orbit": "_C4Orbit", "shuffle": "_C4Shuffle"}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def study(name, device):
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    data = load_graph(name)
    counts = FourCycleCounts.from_edges(data.edge_index, data.num_nodes)
    data = data.to(device)
    config = MODEL_SETTINGS[name]
    masks = [tuple(m.to(device) for m in load_split(name, i, data.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    history = {}
    if name == "chameleon":
        previous = ROOT / "exp_results/c4_orbit_20261201/chameleon"
        for mode, suffix in SUFFIX.items():
            path, = (previous / f"{name}_{BASE}{suffix}").glob("backbone*.json")
            records = json.loads(path.read_text(encoding="utf-8"))["records"]
            assert len(records) == 10
            for i,r in enumerate(records):
                assert (r["split"],r["seed"],r["config"],r["split_hash"]) == (i,42+i,str(config),hashes[i])
            history[mode] = records

    def group(mode, limit, offset=0, pilot=False):
        count = 3 if pilot else 10
        path = dest / f"{'validation' if pilot else 'final'}_{mode}_{limit:g}_{offset}.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        for i in range(len(rows),count):
            seed = 42+i
            if history and limit == .2 and offset == 0:
                row = {k:v for k,v in history[mode][i].items() if k not in ("args","config")}
                if pilot:
                    row = {k:row[k] for k in ("best_val_accuracy","best_epoch","epochs")}
                imported = True
            else:
                seed_everything(seed)
                model = build_variant(name,data,device,BASE+SUFFIX[mode],config=config,
                                      orbit_counts=counts,seed=seed,c4_limit=limit,shuffle_seed=seed+offset)
                row = fit(model,data,masks[i],seed,2000,evaluate_test=not pilot,final_test_only=True)
                imported = False
            row.update(dataset=name,mode=mode,limit=limit,shuffle_offset=offset,split=i,seed=seed,
                       split_hash=hashes[i],config=str(config),imported=imported,phase="validation" if pilot else "final")
            rows.append(row)
            save(path,rows)
        print(name,path.stem,round(mean(r["best_val_accuracy"] for r in rows),5),flush=True)
        return rows

    scores = {}
    for limit in (.2,.1,.4):
        pilot = group("orbit",limit,pilot=True)
        scores[limit] = mean(r["best_val_accuracy"] for r in pilot)
    selected = max(scores,key=scores.get)
    _, meta = counts.inputs("shuffle",42)
    save(dest/"selection.json",dict(dataset=name,device=device,config=str(config),grid=scores,
         selected=selected,pilot_splits=[0,1,2],tie_order=[.2,.1,.4],nodes=data.num_nodes,
         edges=int(counts.degree.sum()//2), **{k:v for k,v in meta.items() if k!="nodes"}))
    group("base",.2)
    for mode in ("count","orbit","shuffle"):
        group(mode,selected)
    if selected != .2:
        group("orbit",.2)
    if name == "chameleon":
        for offset in (0,1000,2000):
            group("shuffle",.2,offset)
    print("DONE",name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",nargs="+",choices=("chameleon","cornell","texas","wisconsin","cora"))
    p.add_argument("--device",required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in args.datasets:
        study(name,args.device)
