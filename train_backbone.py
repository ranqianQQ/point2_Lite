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
from datetime import datetime

from config import DATASETS, MODEL_SETTINGS  
from data import GraphData, load_graph, load_split  
from models import GraphFusionModel, PlainTopoPosModel, copy_shared_parameters
from models.reconstruction import (  
    PlainReconstructionModel,
    UndirectedEdgeReconstruction,
)
from models.topology import POSITION_NOISE, TopologyData, load_topology
from utils import (  
    accuracy,
    choose_device,
    macro_f1,
    mean_and_sample_std,
    seed_everything,
    split_fingerprint,
    write_json,
)

TOPOLOGY_CHANNELS = 256
TOPOLOGY_SAMPLES = 8192
# RDGCN Table 3 provides the topology encoder depth and auxiliary loss weight.
TOPOLOGY_SETTINGS = {"chameleon": (5, .31), "actor": (1, .62)}
BALANCED_TOPOLOGY_WEIGHT = .1
STRUCTURE_RANKS = {"plain_structure_balanced": 0, "plain_structure_positional": 32}
STRUCTURE_VARIANTS = ("plain_structure", *STRUCTURE_RANKS)
RECONSTRUCTION_FUSIONS = {
    "plain_reconstruction": "plain",
    "plainNodefuse_channel_reconstruction": "plainNodefuse_channel",
}
GRAPH_PAE_VARIANT = "plainNodefuse_channel_GraphPAE"
TOPOLOGY_FUSION_VARIANT = "plainNodefuse_channel_TopoFuse"
TOPOLOGY_POSITION_VARIANTS = (TOPOLOGY_FUSION_VARIANT, GRAPH_PAE_VARIANT)
# Mask ratio and position loss weight, respectively.
GRAPH_PAE_SETTINGS = {"chameleon": (0.25, 0.01), "actor": (0.25, 0.01), "squirrel": (0.5, 0.001)}
VARIANTS = (
    "plain",
    "plainNodefuse",
    "plain_reconstruction",
    "plainNodefuse_channel",
    "plainNodefuse_channel_reconstruction",
) + TOPOLOGY_POSITION_VARIANTS + STRUCTURE_VARIANTS
PROJECT_ROOT = Path(__file__).resolve().parent
TOPOLOGY_CACHE = PROJECT_ROOT / "topology_cache"


def fit(
    model: GraphFusionModel,
    data: GraphData,
    masks: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    seed: int,
    max_epochs: int,
    *,
    rec_weight: float = 0.,
    rec_sampling: str = "uniform",
    evaluate_test: bool = True,
) -> Dict[str, float]:
    seed_everything(seed)
    optimizer = model.make_optimizer()
    reconstruction = None
    edge_reconstruction = None
    if isinstance(model, PlainReconstructionModel):
        edge_reconstruction = UndirectedEdgeReconstruction(data.edge_index, data.num_nodes, seed, rec_sampling)
    rec_loss_sum = 0.0
    position_model = model if isinstance(model, PlainTopoPosModel) else None
    position_generator = None
    position_loss_sum = 0.0
    if position_model is not None and position_model.position_decoder is not None:
        position_mask_ratio, position_weight = GRAPH_PAE_SETTINGS.get(data.name, (0.25, 0.01))
        # Keep the denoising RNG separate from backbone dropout for the fusion-only control.
        position_generator = torch.Generator(device=position_model.u.device).manual_seed(seed)
    best_value, best_epoch, best_state = -1., -1, None
    started = time.perf_counter()
    epoch = -1
    best_test_value = -1
    best_test_epoch = -1
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        if edge_reconstruction is not None:
            hidden = model(data.edge_index, data.x)
            logits = model.classifier(hidden)
        elif reconstruction is None:
            logits = model.logits(data.edge_index, data.x)
        else:
            fused, topology = model.embeddings(data.edge_index, data.x)
            logits = model.classifier(fused)
        loss = F.cross_entropy(logits[masks[0]], data.y[masks[0]])
        rec_loss = None
        if edge_reconstruction is not None:
            rec_loss = edge_reconstruction(model.reconstruction_projection(hidden))
            rec_loss_sum += rec_loss.detach().item()
            loss = loss + rec_weight * rec_loss
        position_loss = None
        if position_generator is not None:
            position_loss = position_model.position_reconstruction_loss(
                position_mask_ratio, position_generator,
            )
            position_loss_sum += position_loss.detach().item()
            loss = loss + position_weight * position_loss
        if reconstruction is not None:
            topology_loss = reconstruction(
                topology, TOPOLOGY_SAMPLES, balanced=model.degree_features
            )
            loss = loss + topology_weight * topology_loss
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")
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
                rec_info = (
                    f" | Rec: {rec_loss.item():.4f}"
                    if rec_loss is not None else ""
                )
                if position_loss is not None:
                    rec_info += f" | Pos: {position_loss.item():.4f}"
                print(
                    f"Epoch [{epoch + 1}/{max_epochs}] | "
                    f"Loss: {loss.item():.4f}"
                    f"{rec_info} | "
                    f"Val: {validation:.2%} | "
                    f"Test: {test:.2%} | "
                    f"Best Test: {best_test_value:.2%}",
                    flush=True,
                )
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
        "best_test_epoch": best_test_epoch
    }
    if evaluate_test:
        with torch.no_grad():
            test_logits = model.logits(data.edge_index, data.x)
            metrics["test_accuracy"] = accuracy(test_logits, data.y, masks[2])
            metrics["test_macro_f1"] = macro_f1(test_logits, data.y, masks[2])
    if edge_reconstruction is not None:
        metrics.update(
            reconstruction_loss_mean=rec_loss_sum / (epoch + 1),
            reconstruction_weight=rec_weight,
            reconstruction_sampling=rec_sampling,
            positive_edges=edge_reconstruction.positive_count,
            original_positive_edges=edge_reconstruction.original_positive_count,
            negative_edges_per_epoch=edge_reconstruction.positive_count,
        )
        if rec_sampling != "uniform":
            metrics["positive_coverage"] = (
                edge_reconstruction.positive_count
                / edge_reconstruction.original_positive_count
            )
            metrics["swapped_anchors"] = edge_reconstruction.swapped_count
    if position_model is not None:
        metrics["topology_pe_dim"] = position_model.u.shape[1]
    if position_generator is not None:
        metrics.update(
            position_loss_mean=position_loss_sum / (epoch + 1),
            position_loss_weight=position_weight,
            position_mask_ratio=position_mask_ratio,
            position_noise=POSITION_NOISE,
        )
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


def build_variant(
    name, data, device, variant, *, config=None, topology_data: TopologyData | None = None,
):
    if config is None:
        config = MODEL_SETTINGS[name]

    if variant in TOPOLOGY_POSITION_VARIANTS:
        if topology_data is None:
            topology_data = load_topology(name, data.edge_index, data.num_nodes, TOPOLOGY_CACHE)
        return PlainTopoPosModel(
            data.num_features, data.num_classes, config, topology_data,
            reconstruct_positions=variant == GRAPH_PAE_VARIANT, cache_name=name,
        ).to(device)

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

    if variant in RECONSTRUCTION_FUSIONS:
        return PlainReconstructionModel(
            data.num_features,
            data.num_classes,
            config,
            cache_name=name,
            fusion_mode=RECONSTRUCTION_FUSIONS[variant],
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
    parser.add_argument("--rec-weight", type=float, default=0.05)
    parser.add_argument(
        "--rec-sampling",
        choices=("uniform", "matched_uniform", "degree_matched"),
        default="uniform",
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
    if args.variant in RECONSTRUCTION_FUSIONS and args.rec_weight <= 0:
        raise ValueError("Reconstruction variants require rec-weight > 0.")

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

        data = load_graph(name)
        topology_data = None
        if args.variant in TOPOLOGY_POSITION_VARIANTS:
            topology_data = load_topology(
                name, data.edge_index, data.num_nodes, TOPOLOGY_CACHE,
            ).to(device)
        data = data.to(device)
        config = configs[name]

        for split in range(0, 10):
            masks = tuple(
                mask.to(device)
                for mask in load_split(name, split, data.num_nodes)
            )

            seed = 42 + split
            seed_everything(seed)

            model = build_variant(
                name, data, device, args.variant, config=config, topology_data=topology_data,
            )

            record = fit(
                model,
                data,
                masks,
                seed,
                args.max_epochs,
                rec_weight=args.rec_weight,
                rec_sampling=args.rec_sampling,
            )  # record 就是一次实验的结果记录[一次split]

            record.update(
                dataset=name,
                split=split,
                seed=seed,
                variant=args.variant,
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
        records = dataset_result["records"]
        mean, std = mean_and_sample_std(r["test_accuracy"] for r in records)
        f1_mean, f1_std = mean_and_sample_std(r["test_macro_f1"] for r in records)
        sampling = records[0].get("reconstruction_sampling", "none")
        weight = records[0].get("reconstruction_weight", 0.0)
        position_summary = ""
        if args.variant == GRAPH_PAE_VARIANT:
            position_mean, _ = mean_and_sample_std(r["position_loss_mean"] for r in records)
            position_summary = (
                f"Position Loss Weight: {records[0]['position_loss_weight']:g}\n"
                f"Mean Position Loss: {position_mean:.6f}\n"
            )

        summary_path = results_dir / "backbone.txt"
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        with summary_path.open("a", encoding="utf-8") as f:
            f.write(
                f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"Dataset: {name}\n"
                f"Variant: {args.variant}\n"
                f"Sampling: {sampling}\n"
                f"Rec Weight: {weight:g}\n"
                f"{position_summary}"
                f"Val-selected Test: {mean:.2%} ± {std:.2%}\n"
                f"Val-selected Test Macro-F1: {f1_mean:.2%} ± {f1_std:.2%}\n"
                f"n={len(records)}\n\n"
            )

        print(f"{name} 汇总结果已保存到 backbone.txt", flush=True)

if __name__ == "__main__":
    main()
