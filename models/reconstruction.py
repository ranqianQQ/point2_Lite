"""A training-only edge decoder attached to the Plain representation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model import GraphFusionModel


class PlainReconstructionModel(GraphFusionModel):
    def __init__(
        self, in_channels, class_count, config, cache_name="default", fusion_mode="plain",
    ):
        super().__init__(
            in_channels, class_count, config, spectral=False,
            fusion_mode=fusion_mode, cache_name=cache_name,
        )
        self.reconstruction_projection = nn.Linear(self.classifier[-1].in_features, 32)


class DegreeMatchedNonedges:
    """Index nonneighbors by anchor and the degree of the replaced endpoint."""

    def __init__(self, source: np.ndarray, target: np.ndarray, node_count: int) -> None:
        anchors = np.concatenate((source, target))
        neighbors = np.concatenate((target, source))
        degree = np.bincount(anchors, minlength=node_count)
        self.nodes = np.argsort(degree, kind="stable")
        bucket_start = np.searchsorted(degree[self.nodes], np.arange(node_count + 1))
        bucket_position = np.empty(node_count, dtype=np.int64)
        bucket_position[self.nodes] = np.arange(node_count) - bucket_start[degree[self.nodes]]

        groups, incidence = np.unique(anchors * node_count + degree[neighbors], return_inverse=True)
        self.anchors, degrees = np.divmod(groups, node_count)
        self.starts = bucket_start[degrees]
        slots = np.arange(len(groups)) * node_count
        self_groups = np.flatnonzero(degree[self.anchors] == degrees)
        blocked = np.sort(np.concatenate((
            slots[incidence] + bucket_position[neighbors],
            slots[self_groups] + bucket_position[self.anchors[self_groups]],
        )))
        first = np.searchsorted(blocked, slots)
        blocked_counts = np.diff(first, append=len(blocked))
        available = bucket_start[degrees + 1] - self.starts - blocked_counts
        forward, reverse = np.split(incidence, 2)
        swap = available[forward] == 0
        selected = np.where(swap, reverse, forward)
        self.eligible = available[selected] > 0
        self.swapped_count = int(np.count_nonzero(swap & self.eligible))
        self.selected = selected[self.eligible]
        self.counts = available[self.selected]
        self.slots = slots[self.selected]
        self.first = first[self.selected]
        # Offsets map a rank in a bucket's nonneighbors to its full bucket rank.
        local_index = np.arange(len(blocked)) - np.repeat(first, blocked_counts)
        self.offsets = blocked - local_index

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        rank = rng.integers(self.counts)
        skipped = np.searchsorted(self.offsets, self.slots + rank, side="right") - self.first
        targets = self.nodes[self.starts[self.selected] + rank + skipped]
        return np.stack((self.anchors[self.selected], targets))


class UndirectedEdgeReconstruction:
    """Balanced BCE on original edges and an equal number of sampled nonedges."""

    def __init__(self, edge_index: torch.Tensor, node_count: int, seed: int,
                 sampling: str = "uniform") -> None:
        if sampling not in ("uniform", "matched_uniform", "degree_matched"):
            raise ValueError(f"Unknown reconstruction sampling: {sampling}")
        source, target = edge_index.detach().cpu().numpy()
        low, high = np.minimum(source, target), np.maximum(source, target)
        valid = low < high
        # Rank only the strict upper triangle, without materializing it.
        rows = np.arange(node_count, dtype=np.int64)
        self.row_starts = rows * (2 * node_count - rows - 1) // 2
        positive = np.unique(self.row_starts[low[valid]] + high[valid] - low[valid] - 1)
        self.original_positive_count = len(positive)
        self.negative_count = int(self.row_starts[-1]) - self.original_positive_count
        self.device = edge_index.device
        self.positive_offsets = positive - np.arange(self.original_positive_count)
        pairs = self._decode(positive)
        self.matched = None
        self.swapped_count = 0
        if sampling != "uniform":
            matcher = DegreeMatchedNonedges(*pairs, node_count)
            pairs = pairs[:, matcher.eligible]
            self.swapped_count = matcher.swapped_count
            if sampling == "degree_matched":
                self.matched = matcher
        self.positive_count = pairs.shape[1]
        if self.positive_count == 0 or (self.matched is None and self.negative_count < self.positive_count):
            raise ValueError("Balanced reconstruction requires a nonempty eligible edge and nonedge set.")
        self.positive_pairs = torch.as_tensor(pairs, device=self.device)
        self.rng = np.random.default_rng(seed)
        self.bce = nn.BCEWithLogitsLoss()

    def _decode(self, ranks: np.ndarray) -> np.ndarray:
        source = np.searchsorted(self.row_starts, ranks, side="right") - 1
        target = source + 1 + ranks - self.row_starts[source]
        return np.stack((source, target))

    def sample_negative_pairs(self) -> torch.Tensor:
        if self.matched is not None:
            return torch.as_tensor(self.matched.sample(self.rng), device=self.device)
        ranks = self.rng.choice(self.negative_count, self.positive_count, replace=False)
        ranks += np.searchsorted(self.positive_offsets, ranks, side="right")
        return torch.as_tensor(self._decode(ranks), device=self.device)

    def __call__(self, projected: torch.Tensor) -> torch.Tensor:
        pos_source, pos_target = self.positive_pairs
        neg_source, neg_target = self.sample_negative_pairs()
        positive = (projected[pos_source] * projected[pos_target]).sum(dim=-1)
        negative = (projected[neg_source] * projected[neg_target]).sum(dim=-1)
        return 0.5 * (
            self.bce(positive, torch.ones_like(positive))
            + self.bce(negative, torch.zeros_like(negative))
        )
