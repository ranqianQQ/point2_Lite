"""Ten fixed splits, one common first-block operator design and four controls."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from statistics import mean

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit_operator import OPERATOR_VARIANTS, prepare_operator_inputs
from orbit_baseline import ROOT, load_baseline, read, save
from train_backbone import TOPOLOGY_CACHE, build_variant, fit
from utils import seed_everything, split_fingerprint

DATASETS = ("actor", "chameleon")
OUT = ROOT / "exp_results" / "orbit_operator_20261207"


@torch.no_grad()
def check_initial(model, data):
    model.eval()
    with_aux = model.logits(data.edge_index, data.x)
    op = model.orbit_operator
    model.orbit_operator = None
    plain = model.logits(data.edge_index, data.x)
    model.orbit_operator = op
    torch.testing.assert_close(with_aux, plain, rtol=0, atol=0)
    print(data.name, "initial output matches base exactly", flush=True)


def run(name):
    refs = load_baseline(name)
    graph = load_graph(name)
    data = graph.to("cuda:0")
    masks = [tuple(m.cuda() for m in load_split(name, i, graph.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    if hashes != [r["split_hash"] for r in refs]:
        raise ValueError("Baseline split mismatch")
    bank = None
    for variant, mode in OPERATOR_VARIANTS.items():
        path = OUT / name / f"{mode}.json"
        rows = read(path) if path.exists() else []
        for i, row in enumerate(rows):
            if row["variant"] != variant or any(row[k] != refs[i][k] for k in
                                                 ("dataset", "split", "seed", "split_hash", "config")):
                raise ValueError(f"Incompatible records in {path}")
        if mode in ("Shuffle", "Hop"):
            bank = None
        for i in range(len(rows), 10):
            seed = refs[i]["seed"]
            if bank is None:
                print(name, mode, "preparing operators", i, flush=True)
                bank = prepare_operator_inputs(graph, TOPOLOGY_CACHE, mode, seed).to(data.x.device)
            seed_everything(seed)
            model = build_variant(name, data, data.x.device, variant, seed=seed, operator_inputs=bank)
            if mode == "Node" and i == 0:
                check_initial(model, data)
            with redirect_stdout(StringIO()):
                row = fit(model, data, masks[i], seed, 2000, final_test_only=True)
            row.update(dataset=name, variant=variant, split=i, split_hash=hashes[i], seed=seed,
                       config=str(MODEL_SETTINGS[name]), max_epochs=2000,
                       aux_parameters=sum(p.numel() for p in model.orbit_operator.parameters()),
                       shuffle_seed=seed+10000 if mode == "Shuffle" else None)
            rows.append(row)
            save(path, rows)
            print(name, mode, i, row["epochs"], round(row["training_seconds"], 1), flush=True)
            del model
            if mode == "Shuffle":
                bank = None
        print("COMPLETE", name, mode, *(round(100*mean(r[k] for r in rows), 3)
                                        for k in ("test_accuracy", "test_macro_f1")), flush=True)
    print("FINISHED", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    torch.set_num_threads(1)
    for dataset in parser.parse_args().datasets:
        run(dataset)
