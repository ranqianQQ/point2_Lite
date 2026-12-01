"""Train backbone variants on fixed splits."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
import json
import math
from datetime import datetime

from config import DATASETS, MODEL_SETTINGS  
from data import GraphData, load_graph, load_split  
from models import GraphFusionModel, copy_shared_parameters  
from models.reconstruction import (  
    AdjacencyMSE,
    PlainReconstructionModel,
    UndirectedEdgeReconstruction,
)
from utils import (  
    accuracy,
    choose_device,
    seed_everything,
    split_fingerprint,
    write_json,
)
from models.layers import symmetric_adjacency
from models.structure import PlainStructureModel, directed_positions

TOPOLOGY_CHANNELS = 256
TOPOLOGY_SAMPLES = 8192
# RDGCN Table 3 provides the topology encoder depth and auxiliary loss weight.
TOPOLOGY_SETTINGS = {"chameleon": (5, .31), "actor": (1, .62)}
BALANCED_TOPOLOGY_WEIGHT = .1
STRUCTURE_RANKS = {"plain_structure_balanced": 0, "plain_structure_positional": 32}
STRUCTURE_VARIANTS = ("plain_structure", *STRUCTURE_RANKS)
VARIANTS = (
    "plain",
    "plainNodefuse",
    "plain_reconstruction",
    "plainNodefuse_channel",
    "semantic_context",
) + STRUCTURE_VARIANTS
PROJECT_ROOT = Path(__file__).resolve().parent



def build_context_targets(
    data: GraphData,
    train_mask: torch.Tensor,
    hops: int,
    folds: int = 5,
):
    """
    Build soft k-step neighborhood-label targets for training nodes.

    For each fold, labels of all nodes in that fold are hidden before
    propagation. Therefore, a node is never supervised with a target
    constructed from its own label.
    """
    if folds < 2:
        raise ValueError("context_folds must be >= 2")
    if hops < 1:
        raise ValueError("context targets require hops >= 1")

    device = data.y.device
    node_count = data.num_nodes
    num_classes = data.num_classes
    train_idx = train_mask.nonzero(as_tuple=False).flatten()

    if train_idx.numel() < 2:
        raise ValueError(
            "At least two training nodes are required for cross-fitting."
        )

    fold_count = min(folds, int(train_idx.numel()))

    generator = torch.Generator(device="cpu").manual_seed(2026)
    permutation = torch.randperm(
        train_idx.numel(),
        generator=generator,
    ).to(device)

    fold_ids = torch.empty(
        train_idx.numel(),
        dtype=torch.long,
        device=device,
    )
    fold_ids[permutation] = (
        torch.arange(train_idx.numel(), device=device) % fold_count
    )

    adjacency = symmetric_adjacency(
        data.edge_index,
        node_count,
        data.x.dtype,
    )

    targets = [
        torch.zeros(
            node_count,
            num_classes,
            dtype=data.x.dtype,
            device=device,
        )
        for _ in range(hops)
    ]
    valid_masks = [
        torch.zeros(
            node_count,
            dtype=torch.bool,
            device=device,
        )
        for _ in range(hops)
    ]

    with torch.no_grad():
        for fold in range(fold_count):
            centers = train_idx[fold_ids == fold]

            # Keep only training labels outside the current center fold.
            seed_mask = train_mask.clone()
            seed_mask[centers] = False

            seed_labels = torch.zeros(
                node_count,
                num_classes,
                dtype=data.x.dtype,
                device=device,
            )
            seed_labels[seed_mask] = F.one_hot(
                data.y[seed_mask],
                num_classes=num_classes,
            ).to(data.x.dtype)

            propagated = seed_labels
            for hop_index in range(hops):
                propagated = torch.sparse.mm(adjacency, propagated)
                mass = propagated.sum(dim=-1)
                valid = mass > 1e-12

                distribution = (
                    propagated
                    / mass.clamp_min(1e-12).unsqueeze(-1)
                )

                targets[hop_index][centers] = distribution[centers]
                valid_masks[hop_index][centers] = valid[centers]

    return targets, valid_masks

def fit(
    model: GraphFusionModel,
    data: GraphData,
    masks: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    seed: int,
    max_epochs: int,
    *,
    rec_weight: float = 0.,
    rec_sampling: str = "uniform",
    rec_objective: str = "bce",
    evaluate_test: bool = True,
    semantic_weight: float = 0.1,
    context_weight: float = 0.1,
    context_folds: int = 5,
    gradient_diagnostics: bool = False,
) -> Dict[str, float]:
    seed_everything(seed)
    optimizer = model.make_optimizer()

    if semantic_weight < 0 or context_weight < 0:
        raise ValueError("semantic_weight and context_weight must be non-negative")

    context_targets = None
    context_valid = None
    if model.semantic_context is not None and context_weight > 0:
        context_targets, context_valid = build_context_targets(
            data,
            masks[0],
            model.config.hops,
            folds=context_folds,
        )

    reconstruction = None
    if isinstance(model, PlainStructureModel):
        reconstruction = AdjacencyMSE(data.edge_index, data.num_nodes, seed)
        topology_weight = BALANCED_TOPOLOGY_WEIGHT if model.degree_features else TOPOLOGY_SETTINGS[data.name][1]
    edge_reconstruction = None
    adjacency_mse = None
    if getattr(model, "reconstruction_projection", None) is not None:
        if rec_objective in ("mse", "balanced_mse"):
            adjacency_mse = AdjacencyMSE(data.edge_index, data.num_nodes, seed)
        elif rec_objective == "bce":
            edge_reconstruction = UndirectedEdgeReconstruction(data.edge_index, data.num_nodes, seed, rec_sampling)
        else:
            raise ValueError(f"Unknown adjacency reconstruction loss {rec_objective}")
    best_value, best_epoch, best_state = -1., -1, None
    started = time.perf_counter()
    epoch = -1
    best_test_value = -1
    best_test_epoch = -1
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        aux = None

        if model.semantic_context is not None:
            hidden, aux = model.forward_with_aux(
                data.edge_index,
                data.x,
            )
            logits = model.classifier(hidden)
        elif edge_reconstruction is not None or adjacency_mse is not None:
            hidden = model(data.edge_index, data.x)
            logits = model.classifier(hidden)
        elif reconstruction is None:
            logits = model.logits(data.edge_index, data.x)
        else:
            fused, topology = model.embeddings(data.edge_index, data.x)
            logits = model.classifier(fused)

        loss_cls = F.cross_entropy(
            logits[masks[0]],
            data.y[masks[0]],
        )
        loss = loss_cls

        if aux is not None:
            # The projection learns only through this reconstruction loss.
            loss_sem = aux["semantic_error"][masks[0]].mean()

            context_losses = []
            if context_targets is not None:
                for pred, target, valid in zip(
                    aux["context_logits"],
                    context_targets,
                    context_valid,
                ):
                    selected = masks[0] & valid
                    if selected.any():
                        log_prob = F.log_softmax(
                            pred[selected],
                            dim=-1,
                        )
                        soft_ce = -(
                            target[selected] * log_prob
                        ).sum(dim=-1).mean()
                        context_losses.append(soft_ce)

            if context_losses:
                loss_ctx = torch.stack(context_losses).mean()
            else:
                loss_ctx = logits.new_zeros(())

            loss = (
                loss_cls
                + semantic_weight * loss_sem
                + context_weight * loss_ctx
            )

            if (epoch + 1) % 50 == 0:
                print(
                    f"L_cls={loss_cls.detach().item():.4f} | "
                    f"g*L_sem={(semantic_weight * loss_sem).detach().item():.4f} | "
                    f"b*L_ctx={(context_weight * loss_ctx).detach().item():.4f}"
                    f"L_total={loss.detach().item():.4f}"
                )

        if edge_reconstruction is not None:
            loss = loss + rec_weight * edge_reconstruction(model.reconstruction_projection(hidden))
        if adjacency_mse is not None:
            loss = loss + rec_weight * adjacency_mse(model.reconstruction_projection(hidden),
                                                     TOPOLOGY_SAMPLES, balanced=rec_objective == "balanced_mse")
        if reconstruction is not None:
            topology_loss = reconstruction(
                topology, TOPOLOGY_SAMPLES, balanced=model.degree_features
            )
            loss = loss + topology_weight * topology_loss
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")
        if gradient_diagnostics and epoch == 0 and aux is not None:
            def flat_gradient(component, parameters):
                grads = torch.autograd.grad(
                    component, parameters, retain_graph=True, allow_unused=True
                )
                return torch.cat([
                    torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1)
                    for p, g in zip(parameters, grads)
                ])

            def grad_norm(value):
                return torch.linalg.vector_norm(value).item()

            def grad_cosine(a, b):
                denominator = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
                return float("nan") if denominator.item() < 1e-12 else (torch.dot(a, b) / denominator).item()

            components = {"cls": loss_cls, "sem": semantic_weight * loss_sem,
                          "ctx": context_weight * loss_ctx}
            p_params = tuple(model.semantic_context.semantic_proj.parameters())
            gnn_params = tuple(model.blocks.parameters())
            p_grads = {key: flat_gradient(value, p_params) for key, value in components.items()}
            gnn_grads = {key: flat_gradient(value, gnn_params) for key, value in components.items()}
            print(
                f"[GRAD-DIAG] mode={model.semantic_context.gradient_mode}\n"
                f"  P: cls={grad_norm(p_grads['cls']):.6e}, sem={grad_norm(p_grads['sem']):.6e}, ctx={grad_norm(p_grads['ctx']):.6e}\n"
                f"  P cosine: cls-sem={grad_cosine(p_grads['cls'], p_grads['sem']):.4f}, cls-ctx={grad_cosine(p_grads['cls'], p_grads['ctx']):.4f}, sem-ctx={grad_cosine(p_grads['sem'], p_grads['ctx']):.4f}\n"
                f"  IGNN: cls={grad_norm(gnn_grads['cls']):.6e}, sem={grad_norm(gnn_grads['sem']):.6e}, ctx={grad_norm(gnn_grads['ctx']):.6e}",
                flush=True,
            )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation = accuracy(
                model.logits(data.edge_index, data.x), data.y, masks[1]
            )

            test = accuracy(
                model.logits(data.edge_index, data.x), data.y, masks[2]
            )
            if (epoch + 1) % 50 == 0:
                print(f"Epoch [{epoch + 1}/{max_epochs}] | "f"Loss: {loss.item():.4f} | "f"Val: {validation:.2%} | "f"Test: {test:.2%} | "f"Best Test: {best_test_value:.2%}",flush=True)
            if test > best_test_value:
                best_test_value = test
                best_test_epoch = epoch + 1
        if validation >= best_value:
            best_value = validation
            best_epoch = epoch          
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= model.config.patience:
            break
    if best_state is None:
        raise RuntimeError("No valid model state was produced.")
    model.load_state_dict(best_state)
    model.eval()

    

    metrics = {
        "best_epoch": best_epoch + 1,
        "best_val_accuracy": best_value,
        "epochs": epoch + 1,
        "training_seconds": time.perf_counter() - started,
        "best_test_accuracy": best_test_value,
        "best_test_epoch": best_test_epoch,
    }

    if model.semantic_context is not None:
        metrics["semantic_weight"] = semantic_weight
        metrics["context_weight"] = context_weight
        metrics["context_folds"] = context_folds

        with torch.no_grad():
            _, semantic_aux = model.forward_with_aux(
                data.edge_index,
                data.x,
            )

        for hop_index, ratio in enumerate(
            semantic_aux["residual_ratio"],
            start=1,
        ):
            metrics[f"semantic_residual_ratio_hop_{hop_index}"] = float(
                ratio.item()
            )

    if evaluate_test:
        with torch.no_grad():
            metrics["test_accuracy"] = accuracy(
                model.logits(data.edge_index, data.x), data.y, masks[2]
            )
    if edge_reconstruction is not None:
        metrics["positive_edges"] = edge_reconstruction.positive_count
        if rec_sampling != "uniform":
            metrics["original_positive_edges"] = edge_reconstruction.original_positive_count
            metrics["positive_coverage"] = edge_reconstruction.positive_count / edge_reconstruction.original_positive_count
            metrics["swapped_anchors"] = edge_reconstruction.swapped_count
    if reconstruction is not None:
        metrics.update(
            topology_layers=len(model.topology_layers),
            topology_channels=model.topology_projection.out_features,
            topology_weight=topology_weight,
            topology_samples_per_stratum=TOPOLOGY_SAMPLES,
        )
        if model.degree_features:
            metrics["topology_balanced_mse"] = True
            metrics["topology_positional_rank"] = model.positional_rank
    nchs = model.blocks[0].mixer.nchs
    if nchs is not None:
        attention = nchs.last_attention
        scale = nchs.last_scale
        metrics["attention_entropy"] = float(
            -(attention * attention.clamp_min(1e-12).log()).sum(dim=-1).mean()
        )
        metrics["attention_node_variance"] = float(
            attention.var(dim=0, unbiased=False).mean()
        )
        metrics["mean_abs_scale_minus_one"] = float((scale - 1.0).abs().mean())
    return metrics


def build_variant(name, data, device, variant, *, config=None, semantic_gradient_mode="isolated"):
    if config is None:
        config = MODEL_SETTINGS[name]

    if variant in STRUCTURE_RANKS:
        rank = STRUCTURE_RANKS[variant]
        positions = directed_positions(data.edge_index.to(device), data.num_nodes, rank) if rank else None
        return PlainStructureModel(
            data.num_features, data.num_classes, config, 32, 1, degree_features=True,
            positions=positions,
        ).to(device)

    if variant == "plain_structure":
        topology_layers, _ = TOPOLOGY_SETTINGS[name]
        return PlainStructureModel(
            data.num_features, data.num_classes, config,
            TOPOLOGY_CHANNELS, topology_layers,
        ).to(device)

    if variant in ("plain", "plainNodefuse", "plainNodefuse_channel"):
        return GraphFusionModel(
            data.num_features, data.num_classes, config,
            spectral=False, fusion_mode=variant, cache_name=name,
        ).to(device)

    # 先创建 Plain，保证共享骨干参数初始化一致
    plain = GraphFusionModel(
        data.num_features, data.num_classes, config,
        spectral=False, fusion_mode="plain", cache_name=name,
    ).to(device)

    model = GraphFusionModel(
        data.num_features, data.num_classes, config,
        spectral=(variant == "sfd"),
        fusion_mode=variant,
        cache_name=name,
        semantic_gradient_mode=semantic_gradient_mode,
    ).to(device)

    copy_shared_parameters(plain, model)

    if name == "toy":
        plain.eval()
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                plain.logits(data.edge_index, data.x),
                model.logits(data.edge_index, data.x),
                rtol=0., atol=0.,
            )

    return model

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="qr point2"
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=("toy",) + DATASETS, default=["chameleon"]
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=0.1,
        help="Weight of the semantic reconstruction loss.",
    )
    parser.add_argument("--semantic-gradient-mode", choices=("isolated", "anchored", "joint"), default="isolated", help="Gradient flow strategy for semantic-context disentanglement.")
    parser.add_argument("--gradient-diagnostics", action="store_true", help="Print per-loss gradient norms for the first training epoch.")
    parser.add_argument(
        "--context-weight",
        type=float,
        default=0.1,
        help="Weight of the cross-fitted neighborhood-context loss.",
    )
    parser.add_argument(
        "--context-folds",
        type=int,
        default=5,
        help="Number of cross-fitting folds for context targets.",
    )
    parser.add_argument("--hops", type=int, help="Override propagation hops per block.")
    parser.add_argument("--layers", type=int, help="Override the number of graph fusion blocks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "exp_results" / datetime.now().strftime("%y_%m_%d") / "backbone.json",
        help="结果输出目录"
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="plainNodefuse",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_time = datetime.now().strftime("%H-%M-%S")
    results_dir = args.output.parent

    device = choose_device(args.device)
    overrides = {
        name: value for name, value in (("hops", args.hops), ("layers", args.layers))
        if value is not None
    }
    configs = {name: replace(MODEL_SETTINGS[name], **overrides) for name in args.datasets}

    result = {
        "records": []
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    for name in args.datasets:
        run_time = datetime.now().strftime("%H-%M-%S")
        experiment_dir = results_dir / f"{name}_{args.variant}"
        experiment_dir.mkdir(parents=True, exist_ok=True)

        output_path = experiment_dir / f"backbone{run_time}.json"
        dataset_result = {"records": []}

        data = load_graph(name).to(device)
        config = configs[name]

        for split in range(0, 10):
            masks = tuple(
                mask.to(device)
                for mask in load_split(name, split, data.num_nodes)
            )

            seed = 42 + split
            seed_everything(seed)

            model = build_variant(
                name, data, device, args.variant, config=config,
                semantic_gradient_mode=args.semantic_gradient_mode,
            )

            record = fit(
                model,
                data,
                masks,
                seed,
                args.max_epochs,
                semantic_weight=args.semantic_weight,
                context_weight=args.context_weight,
                context_folds=args.context_folds,
                gradient_diagnostics=args.gradient_diagnostics,
            )  # record 就是一次实验的结果记录[一次split]

            record.update(
                dataset=name,
                split=split,
                seed=seed,
                variant=args.variant,
                semantic_weight=args.semantic_weight,
                semantic_gradient_mode=args.semantic_gradient_mode,
                context_weight=args.context_weight,
                context_folds=args.context_folds,
                hops=config.hops,
                layers=config.layers,
                split_hash=split_fingerprint(masks),
                parameters=sum(
                    p.numel() for p in model.parameters()
                ),
                args=args,
                config=config,
            )

            result["records"].append(record)
            dataset_result["records"].append(record)
            write_json(output_path, dataset_result)

            print(
                name, split, "[变体名字："+args.variant+"]",
                f"test={record['test_accuracy']:.4f}",
                flush=True,
            )

    # 计算平均准确率和样本标准差----汇总实验结果
        scores = [r["test_accuracy"] for r in dataset_result["records"]]
        val_scores = [r["best_val_accuracy"] for r in dataset_result["records"]]
        val_mean = sum(val_scores) / len(val_scores)
        val_std = math.sqrt(sum((x - val_mean) ** 2 for x in val_scores) / (len(val_scores) - 1)) if len(val_scores) > 1 else 0.
        best_scores = [r["best_test_accuracy"] for r in dataset_result["records"]]

        mean = sum(scores) / len(scores)
        std = math.sqrt(
            sum((x - mean) ** 2 for x in scores) / (len(scores) - 1)
        ) if len(scores) > 1 else 0.

        best_mean = sum(best_scores) / len(best_scores)
        best_std = math.sqrt(
            sum((x - best_mean) ** 2 for x in best_scores) / (len(best_scores) - 1)
        ) if len(best_scores) > 1 else 0.

        summary_path = PROJECT_ROOT / "exp_results" / "backbone.txt"
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        with summary_path.open("a", encoding="utf-8") as f:
            f.write(
                f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"Dataset: {name}\n"
                f"Variant: {args.variant}\n"
                f"Gradient Mode: {args.semantic_gradient_mode}\n"
                f"Best Val: {val_mean:.2%} ± {val_std:.2%}\n"
                f"Val-selected Test: {mean:.2%} ± {std:.2%}\n"
                f"Best Test: {best_mean:.2%} ± {best_std:.2%}\n"
                f"n={len(scores)}\n\n"
            )

        print(f"{name} 汇总结果已保存到 backbone.txt", flush=True)

if __name__ == "__main__":
    main()
