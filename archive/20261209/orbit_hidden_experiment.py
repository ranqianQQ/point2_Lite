"""Compare live IGNN zero-hop propagation with a degree-matched permutation."""
import argparse

import torch

from config import MODEL_SETTINGS
from models.orbit_operator import HIDDEN_VARIANTS, ORBIT_KEYS
from orbit_baseline import ROOT, read
from orbit_operator_experiment import ABLATION_OUT, run_variants

DATASETS = ("chameleon", "squirrel", "wisconsin")
RESULTS = ROOT / "exp_results"
OUT = RESULTS / "orbit_hidden27_20261208"
ALIGNED = "plainNodefuse_channel_OrbitOperatorAligned27"


def references(name):
    if name == "wisconsin":
        base_path = RESULTS / "c4_small_20261202" / name / "final_base_0.2_0.json"
    else:
        base_path = RESULTS / "c4_three_graphs_20261202" / name / "test_base_42_0.2.json"
    if name == "chameleon":
        aligned_path = ABLATION_OUT / name / "Aligned27.json"
        aligned = read(aligned_path)
    else:
        tag = "webkb" if name == "wisconsin" else "transfer"
        folder = RESULTS / f"orbit_aligned27_{tag}_20261208" / f"{name}_{ALIGNED}"
        aligned_path, = folder.glob("backbone*.json")
        aligned = read(aligned_path)["records"]
    base = read(base_path)
    if len(base) != 10 or len(aligned) != 10:
        raise ValueError(f"Incomplete references for {name}")
    for i, (b, a) in enumerate(zip(base, aligned)):
        if (b["mode"] != "base" or a["variant"] != ALIGNED
                or tuple(a["orbit_operator"]["weights"]) != ORBIT_KEYS[1:]
                or (b["dataset"], b["split"], b["seed"], b["config"]) !=
                   (name, i, 42+i, str(MODEL_SETTINGS[name]))
                or any(b[k] != a[k] for k in ("dataset", "split", "seed", "split_hash", "config"))):
            raise ValueError(f"Incompatible references for {name}, split {i}")
    return {"Baseline": base, "Aligned27": aligned}, {"Baseline": base_path, "Aligned27": aligned_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    torch.set_num_threads(1)
    for name in parser.parse_args().datasets:
        groups, _ = references(name)
        run_variants(name, groups["Baseline"], HIDDEN_VARIANTS, OUT)
