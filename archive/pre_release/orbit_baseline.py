"""Reuse stored IGNN scores. Optionally fill missing frozen representations."""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "exp_results" / "orbit_relations_20261207"
CACHE = ROOT / "topology_cache" / "orbit_relations_v1"
GRAPHS = ("chameleon", "actor", "squirrel")
BASE = "plainNodefuse_channel"
PREVIOUS = ROOT / "exp_results" / "c4_three_graphs_20261202"


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def train(name, data, masks, split, seed, auxiliary=None):
    seed_everything(seed)
    model = build_variant(name, data, data.x.device, BASE)
    if auxiliary is not None:
        model.blocks[-1].mixer.base.orbit_aux = auxiliary.to(data.x.device)
    with contextlib.redirect_stdout(io.StringIO()):
        row = fit(model, data, masks, seed, 2000, final_test_only=True)
    row.update(dataset=name, split=split, seed=seed, split_hash=split_fingerprint(masks),
               config=str(MODEL_SETTINGS[name]))
    if auxiliary is not None:
        row.update(auxiliary.diagnostics())
    else:
        with torch.no_grad():
            h = model(data.edge_index, data.x).cpu().numpy()
        directory = CACHE / name
        directory.mkdir(exist_ok=True, parents=True)
        np.save(directory / f"h_{seed}.npy", h)
    return row


def load_baseline(name, seed_base=42):
    """Read the shared per-split reference without loading a graph or using CUDA."""
    path = PREVIOUS / name / f"test_base_{seed_base}_0.2.json"
    rows = read(path)
    if len(rows) != 10 or any(
        (r["dataset"], r["split"], r["seed"], r["config"], r["mode"]) !=
        (name, i, seed_base+i, str(MODEL_SETTINGS[name]), "base")
        for i, r in enumerate(rows)
    ):
        raise ValueError(f"Incompatible reference scores in {path}")
    return rows


def baseline(name, prepare_hidden=False):
    rows = load_baseline(name)
    print(name, "reused", len(rows), "baseline splits", flush=True)
    if not prepare_hidden:
        return rows
    missing = [r for r in rows if not (CACHE/name/f"h_{r['seed']}.npy").is_file()]
    if missing:
        data = load_graph(name).to("cuda:0")
        for r in missing:
            masks = tuple(m.cuda() for m in load_split(name, r["split"], data.num_nodes))
            if split_fingerprint(masks) != r["split_hash"]:
                raise ValueError("Frozen representation split does not match the baseline")
            train(name, data, masks, r["split"], r["seed"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-hidden", action="store_true",
                        help="Train only splits missing a required hidden representation.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for graph in GRAPHS:
        baseline(graph, args.prepare_hidden)
