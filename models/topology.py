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
POSITION_NOISE = 0.01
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
    """Learnable Gaussian density basis inspired by GraphPAE's GaussianLayer."""

    def __init__(self) -> None:
        super().__init__()
        self.centers = nn.Parameter(torch.empty(GAUSSIAN_KERNELS).uniform_(0., 0.1))
        self.widths = nn.Parameter(torch.empty(GAUSSIAN_KERNELS).uniform_(0., 0.1))
        self.projection = nn.Linear(GAUSSIAN_KERNELS, TOPOLOGY_WIDTH)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        sigma = self.widths.abs() + 1e-5
        offsets = (distances[:, None] - self.centers) / sigma
        kernels = torch.exp(-0.5 * offsets.square()) / (math.sqrt(2 * math.pi) * sigma)
        return self.projection(kernels)


class TopologyPositionEncoder(nn.Module):
    def __init__(self, pe_dim: int) -> None:
        super().__init__()
        width = TOPOLOGY_WIDTH
        self.node_encoder = nn.Sequential(nn.Linear(pe_dim, width), nn.ReLU(), nn.Linear(width, width))
        self.edge_encoder = GaussianDistanceEncoder()
        self.self_projection = nn.Linear(width, width)
        self.neighbor_projection = nn.Linear(width, width, bias=False)
        self.edge_projection = nn.Linear(width, width, bias=False)
        self.output = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width))

    def forward(
        self,
        positions: torch.Tensor,
        distances: torch.Tensor,
        edges: torch.Tensor,
        adjacency: torch.Tensor,
        degree: torch.Tensor,
    ) -> torch.Tensor:
        initial = self.node_encoder(positions)
        edge_features = self.edge_encoder(distances)
        source, target = edges
        neighborhood = torch.zeros_like(initial)
        neighborhood.index_add_(0, source, edge_features)
        neighborhood.index_add_(0, target, edge_features)
        neighborhood = neighborhood / degree.clamp_min(1)[:, None]
        propagated = F.relu(
            self.self_projection(initial)
            + self.neighbor_projection(torch.sparse.mm(adjacency, initial))
            + self.edge_projection(neighborhood)
        )
        return self.output(torch.cat((initial, propagated), dim=-1))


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
        self.topology_encoder = TopologyPositionEncoder(topology.u.shape[1])
        width = self.classifier[-1].in_features
        self.topology_projection = nn.Linear(TOPOLOGY_WIDTH, width)
        self.topology_gate = nn.Linear(2 * width, width)
        self.position_decoder = PositionDecoder() if reconstruct_positions else None

    def encode_topology(self, positions: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
        return self.topology_encoder(
            positions, distances, self.pos_edge_index, self.topology_adjacency, self.topology_degree,
        )

    def forward(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        hidden = super().forward(edge_index, features)
        topology = self.topology_projection(self.encode_topology(self.u, self.p_clean))
        gate = torch.sigmoid(self.topology_gate(torch.cat((hidden, topology), dim=-1)))
        return hidden + gate * topology

    def position_reconstruction_loss(self, mask_ratio: float, generator: torch.Generator) -> torch.Tensor:
        if self.position_decoder is None:
            raise RuntimeError("This variant does not reconstruct positions.")
        node_count = self.u.shape[0]
        mask_count = max(1, int(mask_ratio * node_count))
        selected = torch.randperm(node_count, device=self.u.device, generator=generator)[:mask_count]
        noisy_positions = self.u.clone()
        noise = torch.empty_like(noisy_positions[selected]).uniform_(
            -POSITION_NOISE, POSITION_NOISE, generator=generator,
        )
        noisy_positions[selected] += noise
        noisy_distances = _edge_distances(noisy_positions, self.pos_edge_index)
        embedding = self.encode_topology(noisy_positions, noisy_distances)

        masked = torch.zeros(node_count, dtype=torch.bool, device=self.u.device)
        masked[selected] = True
        source, target = self.pos_edge_index
        affected = masked[source] | masked[target]
        predicted = self.position_decoder(embedding, self.pos_edge_index[:, affected])
        loss = F.smooth_l1_loss(predicted, self.p_clean[affected], reduction="sum", beta=1.0)
        return loss / affected.sum().clamp_min(1)
