"""Ten fixed splits for the original operators, input ablations or matched controls."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from statistics import mean

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models.orbit_operator import (ABLATION_VARIANTS, CONTROL_VARIANTS, OPERATOR_VARIANTS,
                                   SHUFFLED, input_stage, prepare_operator_inputs)
from orbit_baseline import ROOT, load_baseline, read, save
from train_backbone import TOPOLOGY_CACHE, build_variant, fit
from utils import seed_everything, split_fingerprint

DATASETS = ("actor", "chameleon")
OUT = ROOT / "exp_results" / "orbit_operator_20261207"
ABLATION_OUT = ROOT / "exp_results" / "orbit_operator_ablation_20261208"


def ablations(name):
    # With no pre-projection, all aligned conditions coincide with the raw ones.
    return {variant: mode for variant, mode in ABLATION_VARIANTS.items()
            if mode.startswith("Raw") or input_stage(mode, MODEL_SETTINGS[name]) != "raw"}


def controls(name):
    # The original Hop run is already the aligned control when there is no pre-projection.
    return {variant: mode for variant, mode in CONTROL_VARIANTS.items()
            if mode != "AlignedHop" or input_stage(mode, MODEL_SETTINGS[name]) != "raw"}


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


def run(name, ablate=False, matched=False):
    variants = controls(name) if matched else ablations(name) if ablate else OPERATOR_VARIANTS
    run_variants(name, load_baseline(name), variants, ABLATION_OUT if ablate or matched else OUT)


def run_variants(name, refs, variants, output_dir):
    """Run a fixed set of operators against previously validated split records."""
    graph = load_graph(name)
    data = graph.to("cuda:0")
    masks = [tuple(m.cuda() for m in load_split(name, i, graph.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    if hashes != [r["split_hash"] for r in refs]:
        raise ValueError("Baseline split mismatch")
    bank = None
    new_run = output_dir != OUT
    for variant, mode in variants.items():
        path = output_dir / name / f"{mode}.json"
        rows = read(path) if path.exists() else []
        for i, row in enumerate(rows):
            if row["variant"] != variant or any(row[k] != refs[i][k] for k in
                                                 ("dataset", "split", "seed", "split_hash", "config")):
                raise ValueError(f"Incompatible records in {path}")
        if new_run or mode in ("Shuffle", "Hop"):
            bank = None
        for i in range(len(rows), 10):
            seed = refs[i]["seed"]
            if bank is None:
                print(name, mode, "preparing operators", i, flush=True)
                bank = prepare_operator_inputs(graph, TOPOLOGY_CACHE, mode, seed).to(data.x.device)
            seed_everything(seed)
            model = build_variant(name, data, data.x.device, variant, seed=seed, operator_inputs=bank)
            if (mode == "Node" or new_run) and i == 0:
                check_initial(model, data)
            with redirect_stdout(StringIO()):
                row = fit(model, data, masks[i], seed, 2000, final_test_only=True)
            row.update(dataset=name, variant=variant, split=i, split_hash=hashes[i], seed=seed,
                       config=str(MODEL_SETTINGS[name]), max_epochs=2000,
                       aux_parameters=sum(p.numel() for p in model.orbit_operator.parameters()),
                       shuffle_seed=seed+10000 if mode in SHUFFLED else None)
            if new_run:
                row["input_stage"] = bank.stage
            rows.append(row)
            save(path, rows)
            print(name, mode, i, row["epochs"], round(row["training_seconds"], 1), flush=True)
            del model
            if mode in SHUFFLED:
                bank = None
        print("COMPLETE", name, mode, *(round(100*mean(r[k] for r in rows), 3)
                                        for k in ("test_accuracy", "test_macro_f1")),
              "correction %", round(100*mean(r["orbit_operator"]["correction_norm_ratio"]
                                             for r in rows), 3), flush=True)
    print("FINISHED", name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablate", action="store_true", help="Run input and 0-0 ablations only")
    group.add_argument("--matched", action="store_true", help="Run matched shuffle and hop controls")
    torch.set_num_threads(1)
    args = parser.parse_args()
    for dataset in args.datasets:
        run(dataset, args.ablate, args.matched)
