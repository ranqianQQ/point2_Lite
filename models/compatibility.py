"""Global class-transition estimation and graph-wide logit correction."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _without_self_loops(edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    row = edge_index[0].long()
    column = edge_index[1].long()
    keep = row != column
    return row[keep], column[keep]


def row_normalized_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return sparse D^-1 A without self-loops and its unweighted degree."""
    row, column = _without_self_loops(edge_index.to(device))
    values = torch.ones(row.numel(), dtype=torch.float32, device=device)
    adjacency = torch.sparse_coo_tensor(
        torch.stack((row, column)), values, (num_nodes, num_nodes), device=device
    ).coalesce()
    indices = adjacency.indices()
    values = adjacency.values()
    degree = torch.zeros(num_nodes, dtype=values.dtype, device=device)
    degree.index_add_(0, indices[0], values)
    normalized_values = values / degree[indices[0]].clamp_min(1.)
    normalized = torch.sparse_coo_tensor(
        indices, normalized_values, adjacency.shape, device=device
    ).coalesce()
    return normalized, degree


def _row_l1_normalize(value: torch.Tensor) -> torch.Tensor:
    return value / value.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def estimate_class_compatibility(
    logits: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Estimate a class transition matrix without validation or test labels."""
    node_count, class_count = logits.shape
    adjacency, degree = row_normalized_adjacency(edge_index, node_count, logits.device)
    probability = logits.softmax(dim=-1)
    pseudo_label = probability.clone()
    pseudo_label[train_mask] = F.one_hot(
        labels[train_mask], class_count
    ).to(probability.dtype)

    entropy_gap = (
        math.log(float(class_count))
        + (pseudo_label * pseudo_label.clamp_min(1e-8).log()).sum(dim=1)
    ).clamp_min(0.)
    degree_weight = torch.ones_like(degree)
    low = degree <= class_count
    middle = (degree > class_count) & (degree <= 3 * class_count)
    degree_weight[low] = degree[low] / (2. * class_count)
    degree_weight[middle] = .25 + degree[middle] / (4. * class_count)

    weighted_label = entropy_gap.unsqueeze(1) * pseudo_label
    neighbourhood = _row_l1_normalize(torch.sparse.mm(adjacency, weighted_label))
    centre = _row_l1_normalize(
        (pseudo_label * degree_weight.unsqueeze(1) * entropy_gap.unsqueeze(1)).t()
    )
    compatibility = _row_l1_normalize(centre.matmul(neighbourhood))
    diagnostics = {
        "mean_confidence": float(entropy_gap.mean()),
        "mean_degree_weight": float(degree_weight.mean()),
        "zero_confidence_nodes": float((entropy_gap <= 1e-12).sum()),
    }
    return compatibility, diagnostics


class GlobalClassCorrection(nn.Module):
    """Add one bounded graph-global compatibility residual to node logits."""

    def __init__(
        self,
        compatibility: torch.Tensor,
        initial_strength: float = .1,
        max_strength: float = 4.,
    ) -> None:
        super().__init__()
        matrix = self._normalize(compatibility.detach().float())
        self.register_buffer("base_compatibility", matrix)
        self.matrix_residual = nn.Parameter(torch.zeros_like(matrix))
        self.max_strength = float(max_strength)
        ratio = min(max(initial_strength / max_strength, 1e-6), 1. - 1e-6)
        self.raw_strength = nn.Parameter(torch.tensor(math.log(ratio / (1. - ratio))))

    @staticmethod
    def _normalize(value: torch.Tensor) -> torch.Tensor:
        value = value.clamp_min(0.)
        return value / value.sum(dim=1, keepdim=True).clamp_min(1e-12)

    @staticmethod
    def _centered_log(probability: torch.Tensor) -> torch.Tensor:
        value = probability.clamp_min(1e-8).log()
        return value - value.mean(dim=1, keepdim=True)

    def compatibility(self) -> torch.Tensor:
        return (
            self.base_compatibility.clamp_min(1e-8).log() + self.matrix_residual
        ).softmax(dim=1)

    def strength(self) -> torch.Tensor:
        return self.max_strength * torch.sigmoid(self.raw_strength)

    def regularization(self) -> torch.Tensor:
        return self.matrix_residual.square().mean()

    def forward(
        self,
        logits: torch.Tensor,
        adjacency: torch.Tensor,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
    ) -> torch.Tensor:
        class_count = logits.shape[1]
        probability = logits.softmax(dim=-1)
        seeded = probability.clone()
        seeded[train_mask] = F.one_hot(
            labels[train_mask], class_count
        ).to(probability.dtype)
        propagated = torch.sparse.mm(adjacency, seeded)
        evidence = self._normalize(propagated.matmul(self.compatibility().t()))
        return logits + self.strength() * self._centered_log(evidence)
