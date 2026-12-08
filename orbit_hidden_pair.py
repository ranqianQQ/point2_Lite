"""AutoDL: python -u orbit_hidden_pair.py runs Baseline and Hidden27 on four graphs."""
import argparse
from contextlib import redirect_stdout
from io import StringIO

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from orbit_baseline import BASE, ROOT, read, save
from orbit_operator_experiment import run_variants
from orbit_operator_report import KEYS, pm
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint

GRAPHS = ("wikics", "photo", "roman-empire", "amazon-ratings")
EXTRA_GRAPHS = ("blogcatalog", "flickr")
OUT = ROOT / "exp_results" / "orbit_hidden27_20261208"
HIDDEN = BASE + "_OrbitHidden27"


def baseline(name):
    path = OUT / name / "Baseline.json"
    rows = read(path) if path.exists() else []
    graph = load_graph(name).to("cuda:0")
    config = str(MODEL_SETTINGS[name])
    for i in range(10):
        seed = 42 + i
        masks = tuple(m.cuda() for m in load_split(name, i, graph.num_nodes))
        metadata = dict(dataset=name, variant=BASE, split=i, seed=seed, config=config,
                        split_hash=split_fingerprint(masks), max_epochs=2000)
        if i < len(rows):
            if any(rows[i][k] != v for k, v in metadata.items()):
                raise ValueError(f"Baseline metadata mismatch for {name} split {i}")
            continue
        seed_everything(seed)
        model = build_variant(name, graph, graph.x.device, BASE, seed=seed)
        with redirect_stdout(StringIO()):
            row = fit(model, graph, masks, seed, 2000, final_test_only=True)
        row.update(metadata, parameters=sum(p.numel() for p in model.parameters()))
        rows.append(row)
        save(path, rows)
        print(name, "Baseline", i, row["epochs"], round(row["training_seconds"], 1), flush=True)
        del model
    return rows


def summary(name):
    base, hidden = [read(OUT / name / f"{mode}.json") for mode in ("Baseline", "Hidden27")]
    if len(base) != 10 or len(hidden) != 10:
        raise ValueError(f"Incomplete results for {name}")
    for i, (b, h) in enumerate(zip(base, hidden)):
        if (b["variant"] != BASE or h["variant"] != HIDDEN or h["input_stage"] != "hidden"
                or (b["dataset"], b["split"], b["seed"], b["config"]) !=
                   (name, i, i+42, str(MODEL_SETTINGS[name]))
                or any(b[k] != h[k] for k in ("dataset", "split", "seed", "config", "split_hash", "max_epochs"))):
            raise ValueError(f"Incompatible pair for {name} split {i}")
    for mode, rows in (("Baseline", base), ("Hidden27", hidden)):
        print(f"{name} {mode} | Accuracy (%) {pm(rows, KEYS[0])} | Macro-F1 (%) {pm(rows, KEYS[1])}",
              flush=True)


def main(defaults=GRAPHS):
    parser = argparse.ArgumentParser(description="Run paired Baseline and Hidden27 on fixed splits.")
    parser.add_argument("--datasets", nargs="+", choices=GRAPHS + EXTRA_GRAPHS, default=list(defaults))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for dataset in args.datasets:
        print(f"\n== {dataset} ==", flush=True)
        if not args.report_only:
            refs = baseline(dataset)
            torch.cuda.empty_cache()
            run_variants(dataset, refs, {HIDDEN: "Hidden27"}, OUT)
            torch.cuda.empty_cache()
        summary(dataset)


if __name__ == "__main__":
    main()
