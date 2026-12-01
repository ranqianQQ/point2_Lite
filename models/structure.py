"""Plain backbone with the RDGCN topology encoder and adjacency decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from config import ModelConfig
from .model import GraphFusionModel


def _unique_directed_edges(
    edge_index: torch.Tensor, node_count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    source, target = edge_index
    off_diagonal = source != target
    pairs = torch.unique(source[off_diagonal] * node_count + target[off_diagonal])
    source = torch.div(pairs, node_count, rounding_mode="floor")
    return source, pairs % node_count, pairs


def directed_positions(
    edge_index: torch.Tensor, node_count: int, rank: int,
) -> torch.Tensor:
    """Compute left and right positions from a fixed sparse adjacency sketch."""
    source, target, _ = _unique_directed_edges(edge_index, node_count)
    indegree = torch.bincount(target, minlength=node_count)
    outdegree = torch.bincount(source, minlength=node_count)
    values = outdegree[source].float().rsqrt() * indegree[target].float().rsqrt()
    adjacency = torch.sparse_coo_tensor(
        torch.stack((source, target)), values, (node_count, node_count)
    ).coalesce()
    generator = torch.Generator(device=source.device).manual_seed(2026)
    sketch = torch.randn(
        node_count, rank + 8, device=source.device, generator=generator
    )
    basis = torch.linalg.qr(torch.sparse.mm(adjacency, sketch)).Q
    reverse = adjacency.transpose(0, 1).coalesce()
    for _ in range(2):
        right_basis = torch.linalg.qr(torch.sparse.mm(reverse, basis)).Q
        basis = torch.linalg.qr(torch.sparse.mm(adjacency, right_basis)).Q
    projected = torch.sparse.mm(reverse, basis).T
    left, _, right_t = torch.linalg.svd(projected, full_matrices=False)
    return torch.cat((basis @ left[:, :rank], right_t[:rank].T), dim=-1)


class PlainStructureModel(GraphFusionModel):
    """Concatenate Plain and topology embeddings before node classification."""

    def __init__(
        self,
        in_channels: int,
        class_count: int,
        config: ModelConfig,
        topology_channels: int,
        topology_layers: int,
        *,
        degree_features: bool = False,
        fusion_mode: str = "plain",
        positions: torch.Tensor | None = None,
    ) -> None:
        super().__init__(in_channels, class_count, config, fusion_mode=fusion_mode)
        plain_channels = self.blocks[-1].out_channels
        classifier = nn.Linear(plain_channels + topology_channels, class_count)
        if degree_features or fusion_mode == "plainNodefuse":
            with torch.no_grad():
                classifier.weight[:, :plain_channels].copy_(self.classifier[1].weight)
                classifier.weight[:, plain_channels:].zero_()
                classifier.bias.copy_(self.classifier[1].bias)
        self.classifier[1] = classifier
        self.degree_features = degree_features
        position_width = 0 if positions is None else positions.shape[1]
        self.positional_rank = position_width // 2
        # Positions belong to the fixed input graph and must travel with its checkpoint.
        self.register_buffer("positions", positions)
        self._structure_key = None
        self._structure_input = None
        self.topology_projection = nn.Linear(
            3 + position_width if degree_features else in_channels,
            topology_channels,
            bias=False,
        )
        self.topology_layers = nn.ModuleList(
            nn.Linear(topology_channels, topology_channels)
            for _ in range(topology_layers)
        )

    def _structure_features(
        self, edge_index: torch.Tensor, features: torch.Tensor
    ) -> torch.Tensor:
        node_count = features.shape[0]
        version = None if edge_index.is_inference() else edge_index._version
        position_version = None
        if self.positions is not None and not self.positions.is_inference():
            position_version = self.positions._version
        key = (
            edge_index.data_ptr(), version, features.device, features.dtype, node_count,
            position_version,
        )
        if key != self._structure_key:
            source, target, pairs = _unique_directed_edges(edge_index, node_count)
            reciprocal = torch.isin(target * node_count + source, pairs)
            indegree = torch.bincount(target, minlength=node_count)
            outdegree = torch.bincount(source, minlength=node_count)
            inputs = torch.stack((
                indegree,
                outdegree,
                torch.bincount(source[reciprocal], minlength=node_count),
            ), dim=-1).to(features.dtype).log1p()
            if self.positions is not None:
                inputs = torch.cat((inputs, self.positions.to(features.dtype)), dim=-1)
            self._structure_input = (inputs - inputs.mean(dim=0)) / inputs.std(
                dim=0, unbiased=False
            ).clamp_min(1e-6)
            self._structure_key = key
        return self._structure_input

    def embeddings(
        self, edge_index: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        plain = super().forward(edge_index, features)
        adjacency = self._adjacency(edge_index, features.shape[0], features.dtype)
        inputs = features
        if self.degree_features:
            inputs = self._structure_features(edge_index, features)
        projected = self.topology_projection(inputs)
        topology = projected
        for index, layer in enumerate(self.topology_layers):
            topology = layer(torch.sparse.mm(adjacency, topology))
            if index < len(self.topology_layers) - 1:
                topology = topology.relu()
        structural = topology
        if self.degree_features:
            topology = topology + projected
            structural = .25 * F.layer_norm(topology, (topology.shape[-1],))
        return torch.cat((plain, structural), dim=-1), topology

    def forward(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        fused, _ = self.embeddings(edge_index, features)
        return fused
