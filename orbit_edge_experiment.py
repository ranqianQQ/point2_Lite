"""Run paired OrbitEdge variants on Actor and Chameleon; reuse the stored baseline."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from statistics import mean

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit_edges import EDGE_VARIANTS, load_edge_features
from orbit_baseline import ROOT, load_baseline, read, save
from train_backbone import TOPOLOGY_CACHE, build_variant, fit
from utils import seed_everything, split_fingerprint

DATASETS = ("actor", "chameleon")
OUT = ROOT / "exp_results" / "orbit_edge_20261207"


def run(name):
    refs = load_baseline(name)
    graph = load_graph(name)
    edges = load_edge_features(graph, TOPOLOGY_CACHE)
    data = graph.to("cuda:0")
    masks = [tuple(m.cuda() for m in load_split(name, i, graph.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    if hashes != [r["split_hash"] for r in refs]:
        raise ValueError("Incompatible baseline splits")
    print(name, "using stored baseline and", tuple(edges.descriptors.shape), "edge features", flush=True)
    for variant, mode in EDGE_VARIANTS.items():
        path = OUT / name / f"{mode}.json"
        rows = read(path) if path.exists() else []
        for i, row in enumerate(rows):
            if row["variant"] != variant or any(row[k] != refs[i][k] for k in
                                                 ("dataset", "split", "seed", "split_hash", "config")):
                raise ValueError(f"Incompatible results in {path}")
        for i in range(len(rows), 10):
            seed = refs[i]["seed"]
            seed_everything(seed)
            model = build_variant(name, data, data.x.device, variant, edge_features=edges, seed=seed)
            with redirect_stdout(StringIO()):
                result = fit(model, data, masks[i], seed, 2000, final_test_only=True)
            result.update(dataset=name, variant=variant, split=i, split_hash=hashes[i], seed=seed,
                          max_epochs=2000, config=str(MODEL_SETTINGS[name]),
                          edge_parameters=sum(p.numel() for p in model.edge_gate.parameters()),
                          shuffle_seed=seed+10000 if mode == "OrbitEdge-Shuffle" else None)
            rows.append(result)
            save(path, rows)
            print(name, mode, i, result["epochs"], round(result["training_seconds"], 1), flush=True)
            del model
        print("COMPLETE", name, mode, *(round(100*mean(r[k] for r in rows), 3)
                                        for k in ("test_accuracy", "test_macro_f1")), flush=True)
    print("FINISHED", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    torch.set_num_threads(1)
    for dataset in parser.parse_args().datasets:
        run(dataset)
