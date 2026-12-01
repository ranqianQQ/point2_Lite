"""Paired one-hop experiment on Amazon-Ratings and WikiCS."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from train_backbone import build_variant, fit
from utils import seed_everything, split_fingerprint, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-early-stop", action="store_true",
                        help="Extend runs stopped early to the full 250-epoch budget.")
    check = parser.parse_args().check_early_stop
    output = Path(__file__).resolve().parent / "exp_results" / "context_transfer"
    device = torch.device("cuda:0")
    for dataset in ("amazon-ratings", "wikics"):
        graph = load_graph(dataset).to(device)
        config = replace(
            MODEL_SETTINGS[dataset], hops=1, layers=1, hidden_channels=64,
            cache_hops=False, patience=250 if check else 50,
        )
        if config.row_normalize_features:
            graph.x = torch.nn.functional.normalize(graph.x, p=2, dim=1)
        for split in range(3):
            seed = 42 + split
            masks = tuple(m.to(device) for m in load_split(dataset, split, graph.num_nodes))
            for arm, variant, sem, ctx in (
                ("plain", "plain", 0., 0.),
                ("context_only", "semantic_context", 0., .2),
                ("full", "semantic_context", .1, .2),
            ):
                result_path = output / dataset / f"{arm}_{split}.json"
                if check:
                    original = json.loads(result_path.read_text(encoding="utf-8"))
                    if original["epochs"] == 250:
                        continue
                    result_path = output / "fixed_epochs" / dataset / result_path.name
                seed_everything(seed)
                model = build_variant(dataset, graph, device, variant, config=config,
                                      semantic_gradient_mode="isolated")
                seed_everything(seed)
                metrics = fit(model, graph, masks, seed, 250, semantic_weight=sem,
                              context_weight=ctx, context_folds=5)
                metrics.update(dataset=dataset, split=split, split_hash=split_fingerprint(masks),
                               seed=seed, arm=arm, variant=variant, semantic_weight=sem,
                               context_weight=ctx, semantic_gradient_mode="isolated",
                               config=asdict(config), max_epochs=250)
                write_json(result_path, metrics)
                print(dataset, split, arm, metrics["test_accuracy"], flush=True)
                del model


if __name__ == "__main__":
    main()
