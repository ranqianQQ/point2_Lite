"""Paired module experiments using the same 64-dimensional node gate as run_node_fusion."""

import argparse
import copy
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from config import MODEL_SETTINGS
from data import load_graph, load_split
from fit_correction import fit_correction
from models.compatibility import row_normalized_adjacency
from models.layers import HopMixer, SemanticContextDisentangler
from models.weighted_propagation import EdgeWeights, WeightedPropagation
from models.structure import PlainStructureModel, directed_positions
from train_backbone import TOPOLOGY_SETTINGS, build_variant, fit
from utils import accuracy, seed_everything, split_fingerprint, write_json


FUSIONS = ("sfd", "ncif", "nchs", "nha", "global_hop_scale")
RECONSTRUCTIONS = ("rec_uniform", "rec_matched_uniform", "rec_degree_matched")
CONSTRAINTS = {"semantic": (.1, 0.), "context": (0., .2), "semantic_context": (.1, .2)}
MATRIX_ARMS = ("edge_learned", "edge_random", "rec_mse", "rec_balanced_mse",
               "context_rec", "semantic_context_rec")
CORE_ARMS = ("corrections", "channel_identity", *FUSIONS, *RECONSTRUCTIONS, *CONSTRAINTS, *MATRIX_ARMS)
STRUCTURE_ARMS = ("topology_attributes", "topology_degree", "topology_position")
ARMS = (*CORE_ARMS, *STRUCTURE_ARMS, "ncif_followup", "ncif_balanced_mse")


def compare_corrections(model, graph, masks, seed):
    model.eval()
    with torch.no_grad():
        embeddings = model(graph.edge_index, graph.x).detach()
    state = copy.deepcopy(model.classifier.state_dict())
    adjacency, _ = row_normalized_adjacency(graph.edge_index, graph.num_nodes, graph.x.device)
    result = {}
    for name, mode, seeds in (("identity", "identity", True), ("fixed", "fixed", True),
                              ("unseeded", "learned", False), ("learned", "learned", True)):
        model.classifier.load_state_dict(state)
        correction, metrics = fit_correction(model, embeddings, adjacency, graph, masks, seed,
                                            100, 30, matrix_mode=mode, seed_labels=seeds)
        with torch.no_grad():
            mask = masks[0] if seeds else torch.zeros_like(masks[0])
            logits = correction(model.classifier(embeddings), adjacency, graph.y, mask)
            metrics["test_accuracy"] = accuracy(logits, graph.y, masks[2])
        result[name] = metrics
    return result


def experiment(arm, dataset, graph, config, masks, seed, epochs):
    device = graph.x.device
    seed_everything(seed)
    model = build_variant(dataset, graph, device, "plainNodefuse", config=config)
    options = {}
    if arm in STRUCTURE_ARMS:
        attributes = arm == "topology_attributes"
        positions = directed_positions(graph.edge_index, graph.num_nodes, 32) if arm == "topology_position" else None
        seed_everything(seed)
        model = PlainStructureModel(graph.num_features, graph.num_classes, config,
                                    256 if attributes else 32, TOPOLOGY_SETTINGS[dataset][0] if attributes else 1,
                                    degree_features=not attributes, positions=positions, fusion_mode="plainNodefuse").to(device)
    elif arm == "channel_identity":
        seed_everything(seed)
        channel = build_variant(dataset, graph, device, "plainNodefuse_channel", config=config)
        shared = {k: v for k, v in model.state_dict().items() if ".mixer." not in k}
        channel.load_state_dict({**channel.state_dict(), **shared})
        model = channel
        for block in model.blocks:
            matrix = block.mixer.base.att_trans
            matrix.requires_grad_(False).copy_(torch.eye(config.hops + 1, device=device))
    elif arm in FUSIONS or arm in ("ncif_followup", "ncif_balanced_mse"):
        fusion = "ncif" if arm.startswith("ncif") else arm
        for block in model.blocks:
            block.mixer = HopMixer(block.mixer.base, config.hops, config.hidden_channels, fusion).to(device)
    elif arm in ("edge_learned", "edge_random"):
        adjacency = model._adjacency(graph.edge_index, graph.num_nodes, graph.x.dtype)
        weights = EdgeWeights(adjacency, seed, learned=arm == "edge_learned")
        for block in model.blocks:
            block.propagations = nn.ModuleList(
                WeightedPropagation(weights, old.bias) for old in block.propagations
            )
    if arm in RECONSTRUCTIONS or arm in ("rec_mse", "rec_balanced_mse", "ncif_balanced_mse"):
        model.reconstruction_projection = nn.Linear(config.hidden_channels, 32).to(device)
        if arm in RECONSTRUCTIONS:
            options.update(rec_weight=.1, rec_sampling=arm.removeprefix("rec_"))
        else:
            options.update(rec_weight=.1, rec_objective="mse" if arm == "rec_mse" else "balanced_mse")
    constraint = arm.removesuffix("_rec")
    if constraint in CONSTRAINTS:
        model.semantic_context = SemanticContextDisentangler(
            config.hops, config.hidden_channels, graph.num_classes, gradient_mode="isolated"
        ).to(device)
        options.update(semantic_weight=CONSTRAINTS[constraint][0], context_weight=CONSTRAINTS[constraint][1])
        if arm.endswith("_rec"):
            model.reconstruction_projection = nn.Linear(config.hidden_channels, 32).to(device)
            options.update(rec_weight=.1, rec_objective="balanced_mse")
    metrics = fit(model, graph, masks, seed, epochs, **options)
    if arm == "corrections":
        metrics["matrix_ablations"] = compare_corrections(model, graph, masks, seed)
    if arm == "ncif_followup":
        model.eval()
        with torch.no_grad():
            embeddings = model(graph.edge_index, graph.x).detach()
        adjacency, _ = row_normalized_adjacency(graph.edge_index, graph.num_nodes, device)
        initial_head = copy.deepcopy(model.classifier.state_dict())
        for name, use_context in (("refit", False), ("corrected", True)):
            model.classifier.load_state_dict(initial_head)
            correction, stage = fit_correction(model, embeddings, adjacency, graph, masks, seed,
                                               100, 30, use_context=use_context)
            with torch.no_grad():
                logits = model.classifier(embeddings)
                if use_context:
                    logits = correction(logits, adjacency, graph.y, masks[0])
                stage["test_accuracy"] = accuracy(logits, graph.y, masks[2])
            metrics[name] = stage
    return metrics, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=CORE_ARMS)
    parser.add_argument("--datasets", nargs="+", choices=MODEL_SETTINGS,
                        default=["chameleon", "squirrel", "actor", "pubmed", "amazon-ratings", "wikics"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("exp_results/module_screen"))
    args = parser.parse_args()
    if not 0 <= args.start < args.start + args.splits <= 10:
        parser.error("Use split indices 0 through 9")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for dataset in args.datasets:
        config = replace(MODEL_SETTINGS[dataset], hidden_channels=64, hops=2, layers=1,
                         cache_hops=False, pre_linear=True, patience=250)
        graph = load_graph(dataset).to(device)
        if config.row_normalize_features and dataset != "squirrel":
            graph.x = F.normalize(graph.x, p=2, dim=1)
        for split in range(args.start, args.start + args.splits):
            seed = 42 + split
            masks = tuple(m.to(device) for m in load_split(dataset, split, graph.num_nodes))
            for arm in args.arms:
                path = args.output / dataset / f"{arm}_{split}.json"
                if path.exists():
                    continue
                metrics, options = experiment(arm, dataset, graph, config, masks, seed, 250)
                write_json(path, dict(dataset=dataset, split=split, seed=seed, arm=arm,
                                      split_hash=split_fingerprint(masks), config=asdict(config),
                                      epochs_limit=250, options=options, metrics=metrics))
                print(dataset, split, arm, metrics["test_accuracy"], flush=True)


if __name__ == "__main__":
    main()
