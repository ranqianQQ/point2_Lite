"""Chordless four-cycle counts and a bounded final-block hop-score correction."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


@dataclass
class FourCycleCounts:
    degree: np.ndarray
    cycles: np.ndarray
    partners: np.ndarray

    @classmethod
    def from_edges(cls, edge_index, num_nodes):
        rows, cols = edge_index.detach().cpu().numpy()
        nonloops = rows != cols
        rows, cols = rows[nonloops], cols[nonloops]
        graph = sp.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, cols)),
                              shape=(num_nodes, num_nodes))
        graph = graph.maximum(graph.T).tocsr()
        graph.data.fill(1)
        neighbors = [set(graph.indices[a:b]) for a, b in zip(graph.indptr[:-1], graph.indptr[1:])]
        cycles = np.zeros(num_nodes, dtype=np.int64)
        partners = np.zeros_like(cycles)
        # Process two-hop candidates in blocks to avoid storing the entire graph square.
        for start in range(0, num_nodes, 128):
            common = (graph[start:start + 128] @ graph).tocoo()
            rows = common.row + start
            keep = (common.col > rows) & (common.data >= 2)
            for u, v, k in zip(rows[keep], common.col[keep], common.data[keep]):
                if v in neighbors[u]:
                    continue
                shared = neighbors[u] & neighbors[v]
                # Each nonadjacent pair of common neighbors closes one induced C4.
                twice_chords = sum(len(shared & neighbors[w]) for w in shared)
                count = (k * (k - 1) - twice_chords) // 2
                if count:
                    cycles[u] += count
                    cycles[v] += count
                    partners[u] += 1
                    partners[v] += 1
        return cls(np.diff(graph.indptr), cycles, partners)

    def inputs(self, mode, seed):
        features = [np.log1p(self.cycles)]
        metadata = dict(nodes=len(self.cycles), chordless_cycles=int(self.cycles.sum() // 4),
                        covered_nodes=int(np.count_nonzero(self.cycles)))
        if mode in ("orbit", "shuffle"):
            dispersion = self.partners / np.maximum(1, self.cycles)
            if mode == "shuffle":
                rng = np.random.default_rng(seed)
                strata = defaultdict(list)
                for node, key in enumerate(zip(self.degree, self.cycles)):
                    strata[key].append(node)
                original = dispersion.copy()
                eligible = 0
                for nodes in strata.values():
                    values = original[nodes]
                    if values.min() != values.max():
                        eligible += len(nodes)
                        dispersion[nodes] = rng.permutation(values)
                metadata.update(shuffle_seed=seed, eligible_nodes=eligible,
                                changed_nodes=int(np.count_nonzero(dispersion != original)))
            features.append(dispersion)
        elif mode != "count":
            raise ValueError(f"Unknown C4 mode: {mode}")
        return torch.tensor(np.column_stack(features), dtype=torch.float32), metadata


class FourCycleBias(nn.Module):
    def __init__(self, features, metadata, limit=0.2):
        super().__init__()
        if not isfinite(limit) or limit < 0:
            raise ValueError("C4 bias limit must be finite and nonnegative.")
        self.limit = limit
        self.register_buffer("features", features, persistent=False)
        self.coefficients = nn.Parameter(torch.zeros(features.shape[1]))
        self.metadata = metadata
        self.eval_logits = None

    def forward(self, logits):
        if not self.training:
            self.eval_logits = logits.detach()
        delta = self.limit * torch.tanh(self.features @ self.coefficients)
        return torch.stack((logits[:, 0], logits[:, 1] + delta), dim=1)

    @torch.no_grad()
    def diagnostics(self):
        logits = self.eval_logits
        shift = (self(logits).softmax(1) - logits.softmax(1))[:, 1].abs()
        return dict(**self.metadata, bias_limit=self.limit, coefficients=self.coefficients.tolist(),
                    mean_abs_hop_shift=shift.mean().item(), max_abs_hop_shift=shift.max().item())
