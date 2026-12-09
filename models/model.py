"""Hidden27-QK node classifier."""
import torch
from torch import nn

from config import Config
from .layers import GraphLayer, OrbitAttention
from .orbits import GraphOperators


class Hidden27QK(nn.Module):
    """Fuse first-layer self features across 27 graphlet relations."""

    def __init__(self, in_dim: int, num_classes: int, config: Config):
        super().__init__()
        self.first = GraphLayer(in_dim, config)
        self.layers = nn.ModuleList(
            GraphLayer(config.hidden_dim, config) for _ in range(config.depth - 1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.hidden_dim, num_classes),
        )
        self.attention = OrbitAttention(config.hidden_dim, config.orbit_dim)

    def forward(self, features: torch.Tensor, graph: GraphOperators) -> torch.Tensor:
        hidden, own = self.first(features, graph.adjacency)
        hidden = self.attention(own, hidden, graph)
        for layer in self.layers:
            hidden, _ = layer(hidden, graph.adjacency)
        return self.classifier(hidden)
