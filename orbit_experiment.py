"""Full IGNN orbit comparison. Run after orbit_prepare, orbit_baseline and orbit_probe."""
import argparse
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import torch

from data import load_graph, load_split
from models.orbit_relations import OrbitAuxiliary, normalize, ppmi
from orbit_baseline import CACHE, OUT, GRAPHS, load_baseline, read, save, train
from utils import split_fingerprint

C4, DIAMOND = "raw:8--8", "raw:12--12"
FIXED = {"open2": ["raw:1--1"], "pooled": ["raw:Q"], "c4diag": [C4],
         "diamond": [DIAMOND], "separate": [C4, DIAMOND]}
MODES = ("selected", "shuffle", "role", *FIXED)


@lru_cache(maxsize=4)
def operator(name, key):
    kind, r = key.split(":")
    dest = CACHE / name
    if r == "Q":
        return normalize(sp.load_npz(dest/"8--8.npz") + sp.load_npz(dest/"12--12.npz"))
    if kind == "S":
        return sp.load_npz(dest/f"S_{r}.npz")
    m = sp.load_npz(dest/f"{r}.npz")
    return normalize(m if kind == "raw" else ppmi(m))


def shuffle(operators, degree, seed):
    # Relabel both endpoints within equal-degree groups, using the same
    # permutation across relations. Preserves self exclusion and row profiles.
    rng = np.random.default_rng(seed)
    order = np.arange(len(degree))
    for d in np.unique(degree):
        ids = np.flatnonzero(degree == d)
        order[ids] = rng.permutation(ids)
    return {k: m[order][:, order].tocsr() for k, m in operators.items()}


def run(name, modes=MODES, seed_base=42):
    dest = OUT / name
    choices = read(dest / "selection.json")
    data = load_graph(name).to("cuda:0")
    degree = np.diff(sp.load_npz(CACHE / name / "0-0.npz").indptr)
    suffix = "" if seed_base == 42 else f"_{seed_base}"
    base = load_baseline(name, seed_base)
    masks = [tuple(m.cuda() for m in load_split(name, i, len(degree))) for i in range(10)]
    for mode in modes:
        path = dest / f"{mode}{suffix}.json"
        rows = read(path) if path.exists() else []
        for i in range(len(rows), 10):
            seed = seed_base + i
            if base[i]["split_hash"] != split_fingerprint(masks[i]) or base[i]["seed"] != seed:
                raise ValueError("Baseline mismatch")
            choice = choices[i]
            keys = FIXED.get(mode, [choice["role"]] if mode == "role" else choice["selected"])
            operators = {key: operator(name, key) for key in keys}
            if mode == "shuffle":
                operators = shuffle(operators, degree, seed + 10000)
            if operators:
                row = train(name, data, masks[i], split=i, seed=seed, auxiliary=OrbitAuxiliary(operators))
            else:
                row = dict(base[i], operators=[], mean_ratio=0., max_ratio=0., fallback=True)
            rows.append(row)
            save(path, rows)
            print(name, mode, i, seed, round(row["test_accuracy"]*100, 2),
                  round(row["training_seconds"], 1), flush=True)
        delta = np.mean([r["test_accuracy"]-b["test_accuracy"] for r,b in zip(rows,base)])
        print("COMPLETE", name, mode, seed_base, "delta pp", round(100*delta,3), flush=True)
    operator.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", nargs="+", choices=GRAPHS)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--seed-base", type=int, default=42, choices=[42,1042])
    args = p.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        run(dataset, args.modes, args.seed_base)
