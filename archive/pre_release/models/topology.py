"""Topology-only Laplacian position encoding and denoising for the IGNN backbone."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch
from torch import nn
from torch.nn import functional as F

from config import ModelConfig
from .model import GraphFusionModel


PE_DIM = 50
TOPOLOGY_WIDTH = 64
GAUSSIAN_KERNELS = 128
# After normalizing by Q95, a kernel should span at least one grid step on [0, 1].
MIN_RBF_WIDTH = 1.0 / GAUSSIAN_KERNELS
DISTANCE_QUANTILES = (0.01, 0.25, 0.50, 0.75, 0.95, 0.99)
_CACHE_VERSION = 1


class TopologyData(NamedTuple):
    u: torch.Tensor
    pos_edge_index: torch.Tensor
    p_clean: torch.Tensor
    adjacency: torch.Tensor
    degree: torch.Tensor

    def to(self, device: torch.device) -> TopologyData:
        return TopologyData(*(tensor.to(device) for tensor in self))


def _edge_distances(positions: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    source, target = edges
    return torch.linalg.vector_norm(positions[source] - positions[target], dim=-1)


def _laplacian_positions(
    edge_index: torch.Tensor, weights: torch.Tensor, node_count: int, pe_dim: int,
) -> torch.Tensor:
    row, col = edge_index.numpy()
    normalized = sp.csr_matrix((weights.numpy(), (row, col)), shape=(node_count, node_count))
    laplacian = sp.eye(node_count, format="csr") - normalized
    if pe_dim == node_count:
        # ARPACK requires k < N. Only graphs of at most PE_DIM nodes use dense eigh.
        _, vectors = np.linalg.eigh(laplacian.toarray())
    else:
        start = np.random.default_rng(0).standard_normal(node_count)
        values, vectors = eigsh(laplacian, k=pe_dim, which="SA", v0=start, tol=1e-6)
        vectors = vectors[:, np.argsort(values)]
    return torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float32))


def load_topology(
    name: str, edge_index: torch.Tensor, node_count: int, cache_dir: Path,
) -> TopologyData:
    """Load or compute the smallest Laplacian modes, including the first one."""
    if node_count < 1:
        raise ValueError("Laplacian positions require at least one node.")
    pe_dim = min(PE_DIM, node_count)
    source, target = edge_index.detach().cpu().numpy()
    keep = source != target
    low = np.minimum(source[keep], target[keep])
    high = np.maximum(source[keep], target[keep])
    pairs = np.unique(np.stack((low, high), axis=1), axis=0)
    edges = torch.from_numpy(np.ascontiguousarray(pairs.T))
    bidirectional = torch.cat((edges, edges.flip(0)), dim=1)
    degree = torch.bincount(bidirectional[0], minlength=node_count)
    inv_sqrt_degree = degree.double().clamp_min(1).rsqrt()
    weights = inv_sqrt_degree[bidirectional[0]] * inv_sqrt_degree[bidirectional[1]]
    adjacency = torch.sparse_coo_tensor(
        bidirectional, weights.float(), (node_count, node_count),
    ).coalesce()

    path = cache_dir / f"{name}_pe.pt"
    cached = {}
    if path.is_file():
        try:
            cached = torch.load(path, map_location="cpu")
        except (EOFError, OSError, RuntimeError, pickle.UnpicklingError):
            pass
    if (
        isinstance(cached, dict)
        and cached.get("version") == _CACHE_VERSION
        and all(isinstance(cached.get(key), torch.Tensor) for key in ("u", "pos_edge_index", "p_clean"))
        and cached["u"].shape == (node_count, pe_dim)
        and torch.equal(cached["pos_edge_index"], edges)
        and cached["p_clean"].shape == (edges.shape[1],)
    ):
        return TopologyData(cached["u"], edges, cached["p_clean"], adjacency, degree)

    u = _laplacian_positions(bidirectional, weights, node_count, pe_dim)
    p_clean = _edge_distances(u, edges)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as staging:
        staged = Path(staging) / path.name
        torch.save(
            dict(version=_CACHE_VERSION, u=u, pos_edge_index=edges, p_clean=p_clean),
            staged,
        )
        staged.replace(path)
    return TopologyData(u, edges, p_clean, adjacency, degree)


class GaussianDistanceEncoder(nn.Module):
    """Unit-peak Gaussian RBFs on distances normalized by the clean graph scale."""

    def __init__(self, centers: torch.Tensor) -> None:
        super().__init__()
        self.centers = nn.Parameter(centers.detach().clone())
        gaps = centers.diff()
        spacing = torch.cat((gaps[:1], 0.5 * (gaps[:-1] + gaps[1:]), gaps[-1:]))
        # Duplicate quantiles still get a positive, trainable width. Invert softplus
        # so the initial width equals the local spacing plus the minimum bandwidth.
        spacing = spacing.clamp_min(0.1 * MIN_RBF_WIDTH)
        self.raw_widths = nn.Parameter(spacing + torch.log(-torch.expm1(-spacing)))
        self.projection = nn.Linear(GAUSSIAN_KERNELS, TOPOLOGY_WIDTH)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        sigma = MIN_RBF_WIDTH + F.softplus(self.raw_widths)
        offsets = (distances[:, None] - self.centers) / sigma
        kernels = torch.exp(-0.5 * offsets.square())
        return self.projection(kernels)


class TopologyPositionEncoder(nn.Module):
    def __init__(self, rbf_centers: torch.Tensor) -> None:
        super().__init__()
        width = TOPOLOGY_WIDTH
        self.edge_encoder = GaussianDistanceEncoder(rbf_centers)
        self.output = nn.Sequential(nn.Linear(2 * width + 1, width), nn.ReLU(), nn.Linear(width, width))

    def forward(
        self,
        distances: torch.Tensor,
        edges: torch.Tensor,
        adjacency: torch.Tensor,
        degree: torch.Tensor,
    ) -> torch.Tensor:
        edge_features = self.edge_encoder(distances)
        source, target = edges
        neighborhood = edge_features.new_zeros((degree.numel(), edge_features.shape[1]))
        neighborhood.index_add_(0, source, edge_features)
        neighborhood.index_add_(0, target, edge_features)
        neighborhood = neighborhood / degree.clamp_min(1)[:, None]
        propagated = torch.sparse.mm(adjacency, neighborhood)
        log_degree = torch.log1p(degree.to(neighborhood.dtype))[:, None]
        return self.output(torch.cat((neighborhood, propagated, log_degree), dim=-1))


class PositionDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = TOPOLOGY_WIDTH
        self.network = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, embedding: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = edges
        left, right = embedding[source], embedding[target]
        symmetric_pair = torch.cat((left + right, (left - right).abs(), left * right), dim=-1)
        return self.network(symmetric_pair).squeeze(-1)


class PlainTopoPosModel(GraphFusionModel):
    def __init__(
        self,
        in_channels: int,
        class_count: int,
        config: ModelConfig,
        topology: TopologyData,
        *,
        reconstruct_positions: bool,
        cache_name: str = "default",
    ) -> None:
        super().__init__(
            in_channels, class_count, config,
            spectral=False, fusion_mode="plainNodefuse_channel", cache_name=cache_name,
        )
        self.register_buffer("u", topology.u, persistent=False)
        self.register_buffer("pos_edge_index", topology.pos_edge_index, persistent=False)
        self.register_buffer("p_clean", topology.p_clean, persistent=False)
        self.register_buffer("topology_adjacency", topology.adjacency, persistent=False)
        self.register_buffer("topology_degree", topology.degree, persistent=False)
        # All clean/noisy inputs and decoder targets use this one clean-graph
        # distance scale. The PE cache still stores distances in original units.
        p = topology.p_clean
        center_probs = torch.linspace(0.01, 0.99, GAUSSIAN_KERNELS, device=p.device, dtype=p.dtype)
        if p.numel():
            probs = torch.cat((p.new_tensor(DISTANCE_QUANTILES), center_probs))
            quantiles, centers = torch.quantile(p, probs).split((len(DISTANCE_QUANTILES), GAUSSIAN_KERNELS))
            q95 = quantiles[DISTANCE_QUANTILES.index(0.95)]
            scale = q95 + 1e-8
            if q95 <= 1e-8:
                # A graph with mostly zero distances can still have nonzero edges.
                largest = p.max()
                scale = largest if largest > 1e-8 else p.new_tensor(1.0)
        else:
            quantiles = p.new_zeros(len(DISTANCE_QUANTILES))
            centers = p.new_zeros(GAUSSIAN_KERNELS)
            scale = p.new_tensor(1.0)
        self.register_buffer("p_quantiles", quantiles, persistent=False)
        self.register_buffer("distance_scale", scale, persistent=False)
        # sqrt(trace(Cov(U))/K) is an RMS per-coordinate standard deviation,
        # unchanged by any orthogonal change of basis within the retained space.
        self.register_buffer("u_coordinate_std", self.u.var(dim=0, unbiased=False).mean().sqrt(), persistent=False)
        self.topology_encoder = TopologyPositionEncoder(centers / scale)
        width = self.classifier[-1].in_features
        self.topology_projection = nn.Linear(TOPOLOGY_WIDTH, width)
        self.topology_norm = nn.LayerNorm(width)
        self.topology_gate = nn.Linear(2 * width, width)
        self.topology_scale = nn.Parameter(torch.tensor(0.05))
        self.position_decoder = PositionDecoder() if reconstruct_positions else None

    def encode_topology(self, distances: torch.Tensor) -> torch.Tensor:
        return self.topology_encoder(
            distances / self.distance_scale, self.pos_edge_index, self.topology_adjacency, self.topology_degree,
        )

    def _fusion_parts(self, edge_index: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = super().forward(edge_index, features)
        topology = self.topology_norm(self.topology_projection(self.encode_topology(self.p_clean)))
        gate = torch.sigmoid(self.topology_gate(torch.cat((hidden, topology), dim=-1)))
        return hidden, self.topology_scale * gate * topology

    def forward(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        hidden, residual = self._fusion_parts(edge_index, features)
        return hidden + residual

    def forward_with_fusion_ratio(
        self, edge_index: torch.Tensor, features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, residual = self._fusion_parts(edge_index, features)
        ratio = residual.detach().norm() / (hidden.detach().norm() + 1e-12)
        return hidden + residual, ratio

    def _position_predictions(
        self, mask_ratio: float, generator: torch.Generator, noise_eta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normalized predictions and raw clean/noisy targets on identical edges."""
        if self.position_decoder is None:
            raise RuntimeError("This variant does not reconstruct positions.")
        if not 0.0 < mask_ratio <= 1.0 or not math.isfinite(noise_eta) or noise_eta < 0.0:
            raise ValueError("Expected mask_ratio in (0, 1] and finite noise_eta >= 0.")
        node_count = self.u.shape[0]
        mask_count = max(1, int(mask_ratio * node_count))
        selected = torch.randperm(node_count, device=self.u.device, generator=generator)[:mask_count]
        noisy_positions = self.u.clone()
        noise = torch.randn(
            (mask_count, self.u.shape[1]), device=self.u.device, dtype=self.u.dtype, generator=generator,
        )
        noisy_positions[selected] += (noise_eta * self.u_coordinate_std) * noise
        noisy_distances = _edge_distances(noisy_positions, self.pos_edge_index)
        embedding = self.encode_topology(noisy_distances)

        masked = torch.zeros(node_count, dtype=torch.bool, device=self.u.device)
        masked[selected] = True
        source, target = self.pos_edge_index
        affected = masked[source] | masked[target]
        predicted = self.position_decoder(embedding, self.pos_edge_index[:, affected])
        return predicted, self.p_clean[affected], noisy_distances[affected]

    def position_reconstruction_loss(
        self, mask_ratio: float, generator: torch.Generator, *, noise_eta: float, huber_beta: float,
    ) -> torch.Tensor:
        if not math.isfinite(huber_beta) or huber_beta <= 0:
            raise ValueError("huber_beta must be finite and positive in normalized distance units.")
        predicted, clean, _ = self._position_predictions(mask_ratio, generator, noise_eta)
        loss = F.smooth_l1_loss(predicted, clean / self.distance_scale, reduction="sum", beta=huber_beta)
        return loss / max(1, clean.numel())

    @torch.no_grad()
    def denoising_metrics(self, mask_ratio: float, *, seed: int, noise_eta: float) -> dict:
        """Evaluate the decoder and identity in raw distance units on the same disturbance."""
        generator = torch.Generator(device=self.u.device).manual_seed(seed)
        predicted, clean, noisy = self._position_predictions(mask_ratio, generator, noise_eta)
        metrics = dict(
            affected_edges=clean.numel(), noise_std=(noise_eta * self.u_coordinate_std).item(),
            target_rms=None, relative_perturbation_rmse=None, model_rmse=None,
            identity_rmse=None, denoising_gain=None, pearson=None,
        )
        if not clean.numel():
            return metrics
        predicted = predicted.double() * self.distance_scale
        clean = clean.double()
        model_rmse = (predicted - clean).square().mean().sqrt().item()
        identity_rmse = (noisy.double() - clean).square().mean().sqrt().item()
        target_rms = clean.square().mean().sqrt().item()
        metrics.update(
            target_rms=target_rms, identity_rmse=identity_rmse, model_rmse=model_rmse,
            relative_perturbation_rmse=identity_rmse / target_rms if target_rms else None,
            denoising_gain=1.0 - model_rmse / identity_rmse if identity_rmse else None,
        )
        if clean.numel() > 1 and clean.min() < clean.max() and predicted.min() < predicted.max():
            x = clean - clean.mean()
            y = predicted - predicted.mean()
            metrics["pearson"] = (torch.dot(x, y) / (x.norm() * y.norm())).clamp(-1, 1).item()
        return metrics

    def topology_diagnostics(self) -> dict:
        quantiles = {
            f"q{int(round(q * 100)):02d}": value if self.p_clean.numel() else None
            for q, value in zip(DISTANCE_QUANTILES, self.p_quantiles.tolist())
        }
        return dict(
            distance_quantiles=quantiles, distance_scale=self.distance_scale.item(),
            u_coordinate_std=self.u_coordinate_std.item(), topology_scale=self.topology_scale.item(),
        )

    @torch.no_grad()
    def sign_flip_diagnostics(self) -> dict:
        signs = torch.ones_like(self.u[0])
        signs[::2] = -1
        distances = _edge_distances(self.u, self.pos_edge_index)
        signed_distances = _edge_distances(self.u * signs, self.pos_edge_index)
        embedding = self.encode_topology(distances)
        signed_embedding = self.encode_topology(signed_distances)
        error = signed_embedding - embedding
        return dict(
            distance_max_abs_error=(signed_distances - distances).abs().max().item() if distances.numel() else 0.,
            embedding_max_abs_error=error.abs().max().item(),
            embedding_relative_error=(error.norm() / (embedding.norm() + 1e-12)).item(),
        )
