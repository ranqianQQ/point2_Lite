"""Node-wise channel fusion and graphlet attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from config import Config
from .orbits import NUM_RELATIONS, GraphOperators


def projection(in_dim: int, config: Config, dropout: float) -> nn.Sequential:
    layers = [nn.Dropout(dropout), nn.Linear(in_dim, config.hidden_dim)]
    if config.batch_norm:
        layers.append(nn.BatchNorm1d(config.hidden_dim))
    if config.relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ChannelFusion(nn.Module):
    """Mix hops 0 through K with node-specific attention."""

    def __init__(self, width: int, channels: int):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(width, width)) for _ in range(channels)])
        self.vectors = nn.ParameterList([nn.Parameter(torch.empty(width, 1)) for _ in range(channels)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(channels)])
        self.interaction = nn.Parameter(torch.empty(channels, channels))
        bound = 1 / math.sqrt(width)
        for weight, vector in zip(self.weights, self.vectors):
            nn.init.uniform_(weight, -bound, bound)
            nn.init.uniform_(vector, -1, 1)
        nn.init.uniform_(self.interaction, -1 / math.sqrt(channels), 1 / math.sqrt(channels))

    def forward(self, hops: list[torch.Tensor]) -> torch.Tensor:
        channels = [F.relu(x @ w) for x, w in zip(hops, self.weights)]
        scores = torch.cat([norm(x) @ v for x, norm, v in
                            zip(channels, self.norms, self.vectors)], dim=1)
        weights = (scores.sigmoid() @ self.interaction / len(hops)).softmax(dim=1)
        return len(hops) * (weights.unsqueeze(-1) * torch.stack(channels, dim=1)).sum(dim=1)


class GraphLayer(nn.Module):
    """Return the fused representation and the same self features used in fusion."""

    def __init__(self, in_dim: int, config: Config):
        super().__init__()
        self.input = nn.Identity()
        dropout = config.input_dropout
        if config.pre_project:
            self.input = projection(in_dim, config, dropout)
            in_dim = config.hidden_dim
            dropout = config.hidden_dropout
        self.transforms = nn.ModuleList(
            projection(in_dim, config, dropout) for _ in range(config.hops + 1)
        )
        self.bias = nn.Parameter(torch.zeros(config.hops, in_dim))
        self.fusion = ChannelFusion(config.hidden_dim, config.hops + 1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input(x)
        hops = [self.transforms[0](x)]
        for i in range(1, len(self.transforms)):
            x = torch.sparse.mm(adjacency, x) + self.bias[i - 1]
            hops.append(self.transforms[i](x))
        return self.fusion(hops), hops[0]


class OrbitAttention(nn.Module):
    """Attend to the active graphlet relations at each node."""

    def __init__(self, hidden_dim: int, width: int):
        super().__init__()
        self.project = nn.Linear(hidden_dim, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)
        self.gamma = nn.Parameter(torch.ones(NUM_RELATIONS, 1, width))
        self.beta = nn.Parameter(torch.zeros(NUM_RELATIONS, 1, width))
        self.prior = nn.Parameter(torch.zeros(NUM_RELATIONS, 1))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(width, 1, bias=False)
        self.role = nn.Parameter(torch.zeros(NUM_RELATIONS, 1, width))

    def forward(self, own: torch.Tensor, hidden: torch.Tensor, graph: GraphOperators) -> torch.Tensor:
        x = self.project(own)
        # Restore the relation-major layout after multiplying only nonempty rows.
        packed = torch.mm(graph.orbits, x)
        messages = x.new_zeros(graph.active.numel(), x.size(1))
        messages.index_copy_(0, graph.positions, packed)
        messages = messages.view(NUM_RELATIONS, x.size(0), -1)
        values = F.gelu(messages * self.gamma + self.beta)

        query = self.query(x).unsqueeze(0)
        scores = self.prior + self.score(torch.tanh(query + self.key(values) + self.role)).squeeze(-1)
        # A finite floor keeps softmax defined for nodes with no active relation.
        scores = scores.masked_fill(~graph.active, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=0) * graph.active
        context = (weights.unsqueeze(-1) * values).sum(dim=0)
        gate = self.gate(torch.cat((hidden, context), dim=1)).sigmoid()
        return hidden + gate * self.output(context)
