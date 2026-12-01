"""Compare node gates, projected hop fusion and class compatibility correction."""

import argparse
import copy
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from config import MODEL_SETTINGS
from data import load_graph, load_split
from fit_correction import fit_correction
from models.compatibility import row_normalized_adjacency
from train_backbone import build_variant, fit
from utils import accuracy, choose_device, seed_everything, split_fingerprint, write_json


def evaluate_model(model, graph, masks, adjacency, seed, epochs):
    seed_everything(seed)
    base = fit(model, graph, masks, seed, epochs)
    classifier_state = copy.deepcopy(model.classifier.state_dict())
    model.eval()
    with torch.no_grad():
        embeddings = model(graph.edge_index, graph.x).detach()
    results = {"backbone": base}
    for name, use_context in (("refit", False), ("corrected", True)):
        model.classifier.load_state_dict(classifier_state)
        correction, metrics = fit_correction(
            model, embeddings, adjacency, graph, masks, seed, 100, 30, use_context
        )
        with torch.no_grad():
            logits = model.classifier(embeddings)
            if use_context:
                logits = correction(logits, adjacency, graph.y, masks[0])
            metrics["test_accuracy"] = accuracy(logits, graph.y, masks[2])
        results[name] = metrics
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=MODEL_SETTINGS,
                        default=["chameleon", "squirrel", "actor", "pubmed", "amazon-ratings", "wikics"])
    parser.add_argument("--splits", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--native", action="store_true",
                        help="Use the dataset's configured width, layers, hops and patience.")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--gate-only", action="store_true",
                         help="Run the selected node gate with corrected and head-only comparisons.")
    methods.add_argument("--projected-sum", action="store_true",
                        help="Train the projected-hop ablation with fixed uniform weights.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("exp_results/node_fusion"))
    args = parser.parse_args()
    if not 0 <= args.start <= 10 - args.splits:
        parser.error("Requested splits must fall within 0 through 9.")
    device = choose_device(args.device)
    for dataset in args.datasets:
        graph = load_graph(dataset).to(device)
        config = MODEL_SETTINGS[dataset]
        if not args.native:
            config = replace(config, hidden_channels=64, hops=2, layers=1,
                             cache_hops=False, pre_linear=True, patience=250)
        if config.row_normalize_features and not config.cache_hops and dataset != "squirrel":
            graph.x = F.normalize(graph.x, p=2, dim=1)
        adjacency, _ = row_normalized_adjacency(graph.edge_index, graph.num_nodes, device)
        for split in range(args.start, args.start + args.splits):
            masks = tuple(mask.to(device) for mask in load_split(dataset, split, graph.num_nodes))
            seed = 42 + split
            shared = {}
            variants = ("plainNodefuse",) if args.gate_only else ("plainNodefuse", "plainNodefuse_channel")
            for variant in variants:
                seed_everything(seed)
                model = build_variant(dataset, graph, device, variant, config=config)
                if not shared:
                    shared = {k: v.clone() for k, v in model.state_dict().items()
                              if ".mixer." not in k}
                else:
                    model.load_state_dict({**model.state_dict(), **shared})
                epochs = 2000 if args.native else 250
                if args.projected_sum:
                    if variant == "plainNodefuse":
                        continue
                    for block in model.blocks:
                        # Zero frozen logits give exactly uniform hop weights.
                        block.mixer.base.att_trans.requires_grad_(False).zero_()
                    seed_everything(seed)
                    results = {"backbone": fit(model, graph, masks, seed, epochs)}
                    variant = "projected_sum"
                else:
                    results = evaluate_model(model, graph, masks, adjacency, seed, epochs)
                record = dict(dataset=dataset, variant=variant, seed=seed, split=split,
                              split_hash=split_fingerprint(masks), config=asdict(config),
                              max_epochs=epochs, parameters=sum(p.numel() for p in model.parameters()),
                              results=results)
                write_json(args.output / dataset / f"{variant}_{split}.json", record)
                print(dataset, split, variant,
                      {k: round(v["test_accuracy"] * 100, 2) for k, v in results.items()},
                      flush=True)


if __name__ == "__main__":
    main()
