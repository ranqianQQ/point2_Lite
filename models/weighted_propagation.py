"""Bounded edge weights shared by all hops, as in point2's weighted graph experiment."""

import torch
from torch import nn


class WeightedMM(torch.autograd.Function):
    """Differentiate only stored edges, without forming an N by N gradient."""

    @staticmethod
    def forward(ctx, indices, values, features):
        size = (features.shape[0], features.shape[0])
        matrix = torch.sparse_coo_tensor(indices, values, size).coalesce()
        ctx.save_for_backward(matrix, features)
        return torch.sparse.mm(matrix, features)

    @staticmethod
    def backward(ctx, grad_out):
        matrix, features = ctx.saved_tensors
        grad_values = None
        if ctx.needs_input_grad[1]:
            # indices are unique and sorted before calling this operator.
            grad_values = torch.cat([
                (grad_out[rows] * features[columns]).sum(1)
                for rows, columns in matrix.indices().split(16384, dim=1)
            ])
        return None, grad_values, torch.sparse.mm(matrix.transpose(0, 1), grad_out)


class EdgeWeights(nn.Module):
    def __init__(self, adjacency, seed, learned):
        super().__init__()
        row, col = adjacency.coalesce().indices()
        n = adjacency.size(0)
        ids = torch.minimum(row, col) * n + torch.maximum(row, col)
        pairs, mapping = torch.unique(ids[row != col], return_inverse=True)
        index = torch.full_like(row, pairs.numel())
        index[row != col] = mapping
        self.register_buffer("indices", torch.stack((row, col)))
        self.register_buffer("edge_map", index)
        self.node_count = n
        if learned:
            self.raw = nn.Parameter(torch.zeros(pairs.numel(), device=row.device))
        else:
            self.register_parameter("raw", None)
            generator = torch.Generator().manual_seed(seed)
            self.register_buffer("fixed", (.5 + torch.rand(pairs.numel(), generator=generator)).to(row.device))

    def forward(self, features):
        w = self.fixed if self.raw is None else 1. + .5 * self.raw.tanh()
        values = torch.cat((w, w.new_ones(1)))[self.edge_map]
        row, col = self.indices
        inv = values.new_zeros(self.node_count).index_add(0, row, values).rsqrt()
        normalized = values * inv[row] * inv[col]
        return WeightedMM.apply(self.indices, normalized, features)


class WeightedPropagation(nn.Module):
    def __init__(self, weights, bias):
        super().__init__()
        self.weights = weights
        self.bias = bias

    def forward(self, adjacency, features):
        return self.weights(features) + self.bias
