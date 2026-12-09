"""Train backbone variants on fixed splits."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from config import DATASETS, HIDDEN27_QK, MODEL_SETTINGS
from data import GraphData, load_graph, load_split  
from models import GraphFusionModel, PlainTopoPosModel, copy_shared_parameters
from models.reconstruction import (  
    PlainReconstructionModel,
    UndirectedEdgeReconstruction,
)
from models.topology import TopologyData, load_topology
from models.orbit import FourCycleBias, FourCycleCounts
from models.orbit_edges import EDGE_VARIANTS, load_edge_features
from models.orbit_operator import (ALL_OPERATORS, SHUFFLED, OrbitOperator, input_stage,
                                   prepare_operator_inputs, relation_keys)
from models.layers import OrbitEdgeGate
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
# Mask ratio and reference weight for the gradient calibration pilot.
GRAPH_PAE_SETTINGS = {"chameleon": (0.25, 0.01), "actor": (0.25, 0.01), "squirrel": (0.5, 0.001)}
TOPOLOGY_VERSION = "distance_rbf_scaled_residual_v2"
ORBIT_VARIANTS = {
    "plainNodefuse_channel_C4Count": "count",
    "plainNodefuse_channel_C4Orbit": "orbit",
    "plainNodefuse_channel_C4Shuffle": "shuffle",
}
VARIANTS = (
    "plain",
    "plainNodefuse",
    "plain_reconstruction",
    "plainNodefuse_channel",
    "plainNodefuse_channel_reconstruction",
) + TOPOLOGY_POSITION_VARIANTS + STRUCTURE_VARIANTS + tuple(ORBIT_VARIANTS) + tuple(EDGE_VARIANTS)
QK_VARIANT = "plainNodefuse_channel_OrbitHidden27QK"
OPERATOR_MODES = {**ALL_OPERATORS, QK_VARIANT: "Hidden27"}
VARIANTS += tuple(OPERATOR_MODES)
PROJECT_ROOT = Path(__file__).resolve().parent
TOPOLOGY_CACHE = PROJECT_ROOT / "topology_cache"


def _encoder_gradient_norm(loss, parameters):
    """Measure a loss on the shared parameters without modifying optimizer gradients."""
    if not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    norms = [
        torch.linalg.vector_norm(grad.detach().reshape(-1).double())
        for grad in grads if grad is not None
    ]
    norm = torch.stack(norms).norm().item() if norms else 0.0
    return norm if isfinite(norm) else None


def _position_gradient_sample(epoch, encoder, ce_loss, position_loss, weight):
    parameters = tuple(p for p in encoder.parameters() if p.requires_grad)
    ce_norm = _encoder_gradient_norm(ce_loss, parameters)
    pos_norm = _encoder_gradient_norm(position_loss, parameters)
    # A vanishing CE norm cannot define a useful reference for calibrating lambda.
    raw_ratio = None
    if ce_norm is not None and ce_norm > 1e-12 and pos_norm is not None:
        raw_ratio = pos_norm / (ce_norm + 1e-12)
    weighted_norm = None if pos_norm is None else weight * pos_norm
    ratio = None if raw_ratio is None else weight * raw_ratio
    return {
        "epoch": epoch,
        "ce_gradient_norm": ce_norm,
        "position_gradient_norm": pos_norm,
        "weighted_position_gradient_norm": weighted_norm if weighted_norm is not None and isfinite(weighted_norm) else None,
        "unweighted_gradient_ratio": raw_ratio if raw_ratio is not None and isfinite(raw_ratio) else None,
        "gradient_ratio": ratio if ratio is not None and isfinite(ratio) else None,
    }


def _recommended_weight(samples, target):
    ratios = [s["unweighted_gradient_ratio"] for s in samples if s["unweighted_gradient_ratio"] is not None]
    typical_ratio = median(ratios) if ratios else 0.0
    if typical_ratio <= 0.0:
        return None
    weight = target / typical_ratio
    return weight if isfinite(weight) and weight > 0.0 else None


@torch.no_grad()
def _evaluation_logits(model, data, fusion_ratios, stage=None):
    """At a diagnostic checkpoint, measure the exact residual used for these logits."""
    if isinstance(model, PlainTopoPosModel) and stage is not None:
        fused, ratio = model.forward_with_fusion_ratio(data.edge_index, data.x)
        fusion_ratios[stage] = ratio.item()
        return model.classifier(fused)
    return model.logits(data.edge_index, data.x)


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
    final_test_only: bool = False,
    position_weight: float | None = None,
    noise_eta: float = 0.25,
    huber_beta: float = 0.1,
    gradient_epochs: int = 0,
    gradient_target: float = 0.2,
    mechanism_check: bool = False,
) -> Dict[str, object]:
    seed_everything(seed)
    evaluate_test = evaluate_test and not mechanism_check
    monitor_test = evaluate_test and not final_test_only
    optimizer = model.make_optimizer()
    reconstruction = None
    edge_reconstruction = None
    if isinstance(model, PlainReconstructionModel):
        edge_reconstruction = UndirectedEdgeReconstruction(data.edge_index, data.num_nodes, seed, rec_sampling)
    rec_loss_sum = 0.0
    position_model = model if isinstance(model, PlainTopoPosModel) else None
    position_generator = None
    position_loss_sum = 0.0
    fusion_ratios = {}
    gradient_samples = []
    denoising = {}
    diagnostics = {}
    if position_model is not None:
        position_model.eval()
        with torch.no_grad():
            diagnostics["topology_diagnostics"] = position_model.topology_diagnostics()
            _evaluation_logits(position_model, data, fusion_ratios, "initial")
            if mechanism_check:
                diagnostics["sign_flip_diagnostics"] = position_model.sign_flip_diagnostics()
    if position_model is not None and position_model.position_decoder is not None:
        position_mask_ratio, pilot_weight = GRAPH_PAE_SETTINGS.get(data.name, (0.25, 0.01))
        if position_weight is None:
            position_weight = pilot_weight
        # Keep the denoising RNG separate from backbone dropout for the fusion-only control.
        position_generator = torch.Generator(device=position_model.u.device).manual_seed(seed)
        eval_disturbance = dict(mask_ratio=position_mask_ratio, seed=seed + 1_000_000, noise_eta=noise_eta)
        with torch.no_grad():
            denoising["initial"] = position_model.denoising_metrics(**eval_disturbance)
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
        ce_loss = F.cross_entropy(logits[masks[0]], data.y[masks[0]])
        loss = ce_loss
        rec_loss = None
        if edge_reconstruction is not None:
            rec_loss = edge_reconstruction(model.reconstruction_projection(hidden))
            rec_loss_sum += rec_loss.detach().item()
            loss = loss + rec_weight * rec_loss
        position_loss = None
        if position_generator is not None:
            position_loss = position_model.position_reconstruction_loss(
                position_mask_ratio, position_generator, noise_eta=noise_eta, huber_beta=huber_beta,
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
        if position_loss is not None and epoch < gradient_epochs:
            gradient_samples.append(_position_gradient_sample(
                epoch + 1, position_model.topology_encoder, ce_loss, position_loss, position_weight,
            ))
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            # Epoch checkpoints use clean inputs after the optimizer update.
            stage = f"epoch_{epoch + 1}" if epoch + 1 in (1, 10, 50) else None
            eval_logits = _evaluation_logits(model, data, fusion_ratios, stage)
            validation = accuracy(eval_logits, data.y, masks[1])
            if monitor_test:
                test = accuracy(eval_logits, data.y, masks[2])
                if test > best_test_value:
                    best_test_value = test
                    best_test_epoch = epoch + 1
            if (epoch + 1) % 50 == 0:
                rec_info = (
                    f" | Rec: {rec_loss.item():.4f}"
                    if rec_loss is not None else ""
                )
                if position_loss is not None:
                    rec_info += f" | Pos: {position_loss.item():.4f}"
                test_info = f" | Test: {test:.2%} | Best Test: {best_test_value:.2%}" if monitor_test else ""
                print(
                    f"Epoch [{epoch + 1}/{max_epochs}] | "
                    f"Loss: {loss.item():.4f}"
                    f"{rec_info} | "
                    f"Val: {validation:.2%}{test_info}",
                    flush=True,
                )
        if validation >= best_value:
            best_value = validation
            best_epoch = epoch          
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= model.config.patience:
            break
    if best_state is None:
        raise RuntimeError("No valid model state was produced.")
    if position_generator is not None:
        with torch.no_grad():
            denoising["final"] = position_model.denoising_metrics(**eval_disturbance)
    model.load_state_dict(best_state)
    model.eval()

    metrics = {
        "best_epoch": best_epoch + 1,
        "best_val_accuracy": best_value,
        "epochs": epoch + 1,
        "training_seconds": time.perf_counter() - started,
    }
    orbit_bias = getattr(model.blocks[-1].mixer.base, "orbit_bias", None)
    edge_gate = getattr(model, "edge_gate", None)
    operator = getattr(model, "orbit_operator", None)
    if evaluate_test or position_model is not None or any(m is not None for m in (orbit_bias, edge_gate, operator)):
        best_logits = _evaluation_logits(model, data, fusion_ratios, "best_validation")
    if operator is not None:
        metrics["orbit_operator"] = operator.diagnostics()
    if edge_gate is not None:
        metrics["edge_gate"] = edge_gate.diagnostics()
    if orbit_bias is not None:
        metrics["four_cycle"] = orbit_bias.diagnostics()
    if evaluate_test:
        with torch.no_grad():
            if monitor_test:
                metrics["best_test_accuracy"] = best_test_value
                metrics["best_test_epoch"] = best_test_epoch
            metrics["test_accuracy"] = accuracy(best_logits, data.y, masks[2])
            metrics["test_macro_f1"] = macro_f1(best_logits, data.y, masks[2])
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
        metrics["fusion_ratio"] = fusion_ratios
        metrics.update(diagnostics)
    if position_generator is not None:
        with torch.no_grad():
            denoising["best_validation"] = position_model.denoising_metrics(**eval_disturbance)
        metrics.update(
            position_loss_mean=position_loss_sum / (epoch + 1),
            position_loss_weight=position_weight,
            position_mask_ratio=position_mask_ratio,
            position_noise_eta=noise_eta,
            position_huber_beta=huber_beta,
            position_gradients=gradient_samples,
            gradient_target=gradient_target,
            recommended_position_weight=_recommended_weight(gradient_samples, gradient_target),
            denoising_eval_seed=eval_disturbance["seed"],
            denoising=denoising,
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
    orbit_counts=None, seed=42, c4_limit=0.2, shuffle_seed=None, edge_features=None,
    operator_inputs=None,
):
    if config is None:
        config = MODEL_SETTINGS[name]

    if variant in OPERATOR_MODES:
        mode = OPERATOR_MODES[variant]
        width, lr_mult = HIDDEN27_QK[name] if variant == QK_VARIANT else (32, 1.0)
        if operator_inputs is None:
            operator_inputs = prepare_operator_inputs(data, TOPOLOGY_CACHE, mode, seed, config=config)
        if operator_inputs.stage != input_stage(mode, config) or operator_inputs.names != relation_keys(mode):
            raise ValueError("Operator cache does not match the requested input stage or relations")
        model = GraphFusionModel(data.num_features, data.num_classes, config, spectral=False,
                                 fusion_mode="plainNodefuse_channel", cache_name=name)
        dim = data.num_features if operator_inputs.stage in ("raw", "dropout") else config.hidden_channels
        model.orbit_operator = OrbitOperator(operator_inputs, model.blocks[0].out_channels, mode,
                                             width=width, input_dim=dim)
        model.orbit_lr_multiplier = lr_mult
        return model.to(device)

    if variant in EDGE_VARIANTS:
        if config.cache_hops or config.hops != 1:
            raise ValueError("OrbitEdge requires one-hop blocks without cached propagation.")
        mode = EDGE_VARIANTS[variant]
        if edge_features is None:
            edge_features = load_edge_features(data, TOPOLOGY_CACHE, mode == "AttrEdge")
        model = GraphFusionModel(data.num_features, data.num_classes, config, spectral=False,
                                 fusion_mode="plainNodefuse_channel", cache_name=name)
        descriptors = edge_features.select(mode, seed + 10000)
        model.edge_gate = OrbitEdgeGate(data.num_features, edge_features.index, descriptors)
        return model.to(device)

    if variant in ORBIT_VARIANTS:
        if config.hops != 1 or config.layers < 1:
            raise ValueError("C4 fusion requires zero-hop and one-hop inputs and at least one block.")
        if orbit_counts is None:
            orbit_counts = FourCycleCounts.from_edges(data.edge_index, data.num_nodes)
        features, metadata = orbit_counts.inputs(ORBIT_VARIANTS[variant], seed if shuffle_seed is None else shuffle_seed)
        model = GraphFusionModel(data.num_features, data.num_classes, config, spectral=False,
                                 fusion_mode="plainNodefuse_channel", cache_name=name)
        model.blocks[-1].mixer.base.orbit_bias = FourCycleBias(features, metadata, c4_limit)
        return model.to(device)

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

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=("toy",) + DATASETS, default=["chameleon"]
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--c4-limit", type=float, default=0.2, help="C4 one-hop logit bias limit.")
    parser.add_argument("--c4-shuffle-offset", type=int, default=0, help="Add to the split seed for the C4 permutation only.")
    parser.add_argument("--final-test-only", action="store_true",
                        help="Evaluate test metrics only at the validation-selected checkpoint.")
    parser.add_argument("--max-epochs", type=int, help="Default: 50 for a mechanism check, otherwise 2000.")
    parser.add_argument("--splits", type=int, nargs="+", choices=range(10),
                        help="Fixed split indices. Default: 0 for a mechanism check, otherwise 0 through 9.")
    parser.add_argument("--mechanism-check", action="store_true",
                        help="Run GraphPAE diagnostics without test-set evaluation and save position_calibration.json.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--position-weight", type=float, help="Fixed coefficient of the normalized position loss.")
    weights.add_argument("--position-calibration", type=Path,
                         help="Use each dataset's position weight, noise eta and Huber beta from a pilot JSON.")
    parser.add_argument("--noise-eta", type=float, help="Relative Gaussian noise scale (default: 0.25).")
    parser.add_argument("--huber-beta", type=float, help="Huber transition in normalized distance units (default: 0.1).")
    parser.add_argument("--gradient-epochs", type=int,
                        help="Measure shared encoder gradient norms for the first N epochs (pilot default: 10).")
    parser.add_argument("--gradient-target", type=float, default=0.2,
                        help="Target weighted position/CE gradient norm ratio for calibration.")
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
    args = parser.parse_args(argv)
    if args.variant == QK_VARIANT:
        if set(args.datasets) - HIDDEN27_QK.keys():
            parser.error("Hidden27-QK presets available for " + ", ".join(HIDDEN27_QK))
        args.final_test_only = True
    if args.max_epochs is None:
        args.max_epochs = 50 if args.mechanism_check else 2000
    if args.splits is None:
        args.splits = [0] if args.mechanism_check else list(range(10))
    if args.gradient_epochs is None:
        args.gradient_epochs = 10 if args.mechanism_check else 0
    if args.max_epochs < 1 or args.gradient_epochs < 0:
        parser.error("--max-epochs must be positive and --gradient-epochs must be nonnegative.")
    if len(set(args.splits)) != len(args.splits):
        parser.error("--splits must contain distinct split indices.")
    if args.variant == GRAPH_PAE_VARIANT:
        if args.mechanism_check:
            if args.position_calibration is not None or args.gradient_epochs == 0:
                parser.error("A mechanism check needs gradient measurements and a pilot weight.")
        elif args.position_weight is None and args.position_calibration is None:
            parser.error("GraphPAE needs a fixed --position-weight or a pilot --position-calibration file. "
                         "Use --mechanism-check to calibrate first.")
    elif (args.mechanism_check or args.position_weight is not None or args.position_calibration is not None
          or args.noise_eta is not None or args.huber_beta is not None or args.gradient_epochs):
        parser.error("Position loss and mechanism-check options require the GraphPAE variant.")
    if args.position_calibration is not None and (args.noise_eta is not None or args.huber_beta is not None):
        parser.error("The calibration file already supplies --noise-eta and --huber-beta.")
    if args.noise_eta is None:
        args.noise_eta = 0.25
    if args.huber_beta is None:
        args.huber_beta = 0.1
    if not all(isfinite(x) and x > 0 for x in (args.noise_eta, args.huber_beta, args.gradient_target)):
        parser.error("--noise-eta, --huber-beta and --gradient-target must be finite and positive.")
    if args.position_weight is not None and (not isfinite(args.position_weight) or args.position_weight < 0):
        parser.error("--position-weight must be finite and nonnegative.")
    return args


def load_position_calibration(path, configs):
    """Read all requested datasets before starting any of the formal runs."""
    with path.open(encoding="utf-8") as handle:
        calibration = json.load(handle)
    if not isinstance(calibration, dict) or calibration.get("topology_version") != TOPOLOGY_VERSION:
        raise ValueError(f"Incompatible GraphPAE calibration: {path}")
    datasets = calibration.get("datasets")
    if not isinstance(datasets, dict):
        raise ValueError(f"Missing datasets in GraphPAE calibration: {path}")
    selected = {}
    for name, config in configs.items():
        entry = datasets.get(name)
        if not isinstance(entry, dict) or entry.get("config") != str(config):
            raise ValueError(f"Missing or mismatched pilot configuration for {name} in {path}")
        values = [entry.get(key) for key in ("position_weight", "noise_eta", "huber_beta")]
        if not all(type(x) in (int, float) and isfinite(x) and x > 0 for x in values):
            raise ValueError(f"No usable position calibration for {name} in {path}")
        selected[name] = values
    return selected


def main() -> None:
    args = parse_args()
    if args.variant in RECONSTRUCTION_FUSIONS and args.rec_weight <= 0:
        raise ValueError("Reconstruction variants require rec-weight > 0.")

    results_dir = args.output.parent

    device = choose_device(args.device)
    overrides = {
        name: value for name, value in (("hops", args.hops), ("layers", args.layers))
        if value is not None
    }
    configs = {name: replace(MODEL_SETTINGS[name], **overrides) for name in args.datasets}
    calibrated = load_position_calibration(args.position_calibration, configs) if args.position_calibration else {}
    pilot_entries = {}

    results_dir.mkdir(parents=True, exist_ok=True)

    for name in args.datasets:
        run_time = datetime.now().strftime("%H-%M-%S")
        experiment_dir = results_dir / f"{name}_{args.variant}"
        experiment_dir.mkdir(parents=True, exist_ok=True)

        output_path = experiment_dir / f"backbone{run_time}.json"
        dataset_result = {"records": []}

        data = load_graph(name)
        operator_mode = OPERATOR_MODES.get(args.variant)
        operator_inputs = (prepare_operator_inputs(data, TOPOLOGY_CACHE, operator_mode,
                                                   config=configs[name]).to(device)
                           if operator_mode and operator_mode not in SHUFFLED else None)
        edge_features = (load_edge_features(data, TOPOLOGY_CACHE, EDGE_VARIANTS[args.variant] == "AttrEdge")
                         if args.variant in EDGE_VARIANTS else None)
        orbit_counts = (FourCycleCounts.from_edges(data.edge_index, data.num_nodes)
                        if args.variant in ORBIT_VARIANTS else None)
        topology_data = None
        if args.variant in TOPOLOGY_POSITION_VARIANTS:
            topology_data = load_topology(
                name, data.edge_index, data.num_nodes, TOPOLOGY_CACHE,
            ).to(device)
        data = data.to(device)
        config = configs[name]
        pos_weight, noise_eta, huber_beta = calibrated.get(
            name, (args.position_weight, args.noise_eta, args.huber_beta)
        )

        for split in args.splits:
            masks = tuple(
                mask.to(device)
                for mask in load_split(name, split, data.num_nodes)
            )

            seed = 42 + split
            seed_everything(seed)

            model = build_variant(
                name, data, device, args.variant, config=config, topology_data=topology_data,
                orbit_counts=orbit_counts, seed=seed, edge_features=edge_features,
                operator_inputs=operator_inputs,
                c4_limit=args.c4_limit, shuffle_seed=seed + args.c4_shuffle_offset,
            )

            record = fit(
                model,
                data,
                masks,
                seed,
                args.max_epochs,
                rec_weight=args.rec_weight,
                rec_sampling=args.rec_sampling,
                position_weight=pos_weight,
                noise_eta=noise_eta,
                huber_beta=huber_beta,
                gradient_epochs=args.gradient_epochs,
                gradient_target=args.gradient_target,
                mechanism_check=args.mechanism_check,
                evaluate_test=not args.mechanism_check,
                final_test_only=args.final_test_only,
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

            if args.variant == QK_VARIANT:
                width, lr_mult = HIDDEN27_QK[name]
                record["setting"] = dict(control="node", width=width, lr_mult=lr_mult, scale=1.0)
            if args.variant in TOPOLOGY_POSITION_VARIANTS:
                record["topology_version"] = TOPOLOGY_VERSION
            dataset_result["records"].append(record)
            write_json(output_path, dataset_result)

            if args.mechanism_check:
                print(f"{name} split {split}: recommended position weight = "
                      f"{record['recommended_position_weight']}; diagnostics: {output_path}", flush=True)
                continue
            print(
                name, split, "[变体名字："+args.variant+"]",
                f"test={record['test_accuracy']:.4f}",
                flush=True,
            )

        records = dataset_result["records"]
        if args.mechanism_check:
            weights = [r["recommended_position_weight"] for r in records]
            pilot_entries[name] = {
                "position_weight": median(weights) if all(w is not None for w in weights) else None,
                "noise_eta": noise_eta, "huber_beta": huber_beta,
                "config": str(config), "splits": args.splits, "gradient_target": args.gradient_target,
                "diagnostics": output_path.relative_to(results_dir).as_posix(),
            }
            continue
        mean, std = mean_and_sample_std(r["test_accuracy"] for r in records)
        f1_mean, f1_std = mean_and_sample_std(r["test_macro_f1"] for r in records)
        sampling = records[0].get("reconstruction_sampling", "none")
        weight = records[0].get("reconstruction_weight", 0.0)
        position_summary = ""
        if args.variant == GRAPH_PAE_VARIANT:
            position_mean, _ = mean_and_sample_std(r["position_loss_mean"] for r in records)
            position_summary = (
                f"Position Loss Weight: {records[0]['position_loss_weight']:g}\n"
                f"Position Noise Eta: {noise_eta:g}\n"
                f"Position Huber Beta: {huber_beta:g}\n"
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

    if args.mechanism_check:
        path = results_dir / "position_calibration.json"
        with TemporaryDirectory(dir=results_dir) as staging:
            staged = Path(staging) / path.name
            write_json(staged, {"topology_version": TOPOLOGY_VERSION, "datasets": pilot_entries})
            staged.replace(path)
        print(f"Position calibration: {path}", flush=True)

if __name__ == "__main__":
    main()
