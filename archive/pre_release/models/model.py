"""The compact multi-layer graph fusion backbone."""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn

from config import ModelConfig
from .layers import MultiHopBlock, symmetric_adjacency


class GraphFusionModel(nn.Module):
    """Multi-hop backbone with optional learnable spectral detail gates."""

    def __init__(
        self,
        in_channels: int,
        class_count: int,
        config: ModelConfig,
        spectral: bool = True,
        fusion_mode: Optional[str] = None,
        cache_name: str = "default",
    ) -> None:
        super().__init__()
        self.config = config
        self.fusion_mode = fusion_mode or ("sfd" if spectral else "plain")
        self.spectral = self.fusion_mode == "sfd"
        blocks: List[MultiHopBlock] = []
        current_channels = in_channels
        for layer in range(config.layers):
            block = MultiHopBlock(
                in_channels=current_channels,
                hidden_channels=config.hidden_channels,
                hops=config.hops,
                fusion=config.fusion,
                spectral=self.spectral,
                fusion_mode=self.fusion_mode,
                cache_hops=config.cache_hops if layer == 0 else False,
                pre_linear=config.pre_linear,
                input_dropout=config.input_dropout,
                hidden_dropout=config.hidden_dropout,
                normalization=config.normalization,
                activation=config.activation,
                cache_name=cache_name,
                row_normalize_features=config.row_normalize_features if layer == 0 else False,
            )
            blocks.append(block)
            current_channels = block.out_channels
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Sequential(
            nn.Dropout(config.classifier_dropout),
            nn.Linear(current_channels, class_count),
        )
        self._adjacency_key = None
        self._cached_adjacency = None
        self.edge_gate = None
        self.orbit_operator = None
        self.orbit_lr_multiplier = 1.0

    def _adjacency(
        self,
        edge_index: torch.Tensor,
        node_count: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (edge_index.data_ptr(), str(edge_index.device), node_count, dtype)
        if key != self._adjacency_key or self._cached_adjacency is None:
            self._cached_adjacency = symmetric_adjacency(
                edge_index, node_count, dtype
            )
            self._adjacency_key = key
        return self._cached_adjacency

    def forward(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        adjacency = self._adjacency(
            edge_index, int(features.shape[0]), features.dtype
        )
        if self.edge_gate is not None:
            adjacency = self.edge_gate(adjacency, features)
        hidden = features
        for i, block in enumerate(self.blocks):
            operator = self.orbit_operator if i == 0 else None
            if operator is not None and operator.stage != "raw":
                hidden, shared = block(hidden, adjacency, share_input=operator.stage)
                hidden = operator(shared, hidden)
            else:
                hidden = block(hidden, adjacency)
                if operator is not None:
                    hidden = operator(features, hidden)
        return hidden

    def logits(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self(edge_index, features))

    def make_optimizer(self) -> torch.optim.Optimizer:
        base_lr = self.config.learning_rate
        gates, backbone, nchs_gain, orbit = [], [], [], []
        for name, parameter in self.named_parameters():
            if self.orbit_lr_multiplier != 1.0 and name.startswith("orbit_operator."):
                orbit.append(parameter)
            elif name.endswith("detail_gates"):
                gates.append(parameter)
            elif name.endswith("nchs.raw_gain") and self.fusion_mode in ("nchs_gain2", "nchs_gain4"):
                nchs_gain.append(parameter)
            else:
                backbone.append(parameter)
        groups = [{"params": backbone, "lr": base_lr}]
        if orbit:
            groups.append({"params": orbit, "lr": base_lr * self.orbit_lr_multiplier})
        if gates:
            groups.append(
                {
                    "params": gates,
                    "lr": base_lr * self.config.gate_lr_multiplier,
                }
            )
        if nchs_gain:
            multiplier = 2.0 if self.fusion_mode == "nchs_gain2" else 4.0
            groups.append({"params": nchs_gain, "lr": base_lr * multiplier})
        return torch.optim.Adam(groups, weight_decay=self.config.weight_decay)


def copy_shared_parameters(
    source: GraphFusionModel,
    target: GraphFusionModel,
) -> None:
    """Give two variants exactly the same shared initialization."""
    source_state = source.state_dict()
    target_state = target.state_dict()
    for name, value in source_state.items():
        if name not in target_state or target_state[name].shape != value.shape:
            raise ValueError(f"Cannot copy shared parameter: {name}")
        target_state[name] = value.clone()
    target.load_state_dict(target_state)
