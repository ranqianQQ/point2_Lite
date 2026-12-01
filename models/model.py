"""The compact multi-layer graph fusion backbone."""

from __future__ import annotations

from typing import List, Optional

import torch
from torch import nn

from config import ModelConfig
from .layers import (
    MultiHopBlock,
    SemanticContextDisentangler,
    symmetric_adjacency,
)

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
        semantic_gradient_mode: str = "isolated",
    ) -> None:
        super().__init__()
        self.config = config

        self.fusion_mode = fusion_mode or (
            "sfd" if spectral else "plain"
        )

        self.semantic_context_enabled = (
            self.fusion_mode == "semantic_context"
        )

        # 新变体仍然使用原始 Plain 的 HopMixer。
        block_mode = (
            "plain"
            if self.semantic_context_enabled
            else self.fusion_mode
        )

        self.spectral = block_mode == "sfd"

        blocks: List[MultiHopBlock] = []
        current_channels = in_channels
        for layer in range(config.layers):
            block = MultiHopBlock(
                in_channels=current_channels,
                hidden_channels=config.hidden_channels,
                hops=config.hops,
                fusion=config.fusion,
                spectral=self.spectral,
                fusion_mode=block_mode,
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
        self.semantic_context = (
            SemanticContextDisentangler(
                hops=config.hops,
                width=config.hidden_channels,
                num_classes=class_count,
                gradient_mode=semantic_gradient_mode,
            )
            if self.semantic_context_enabled
            else None
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.classifier_dropout),
            nn.Linear(current_channels, class_count),
        )
        self._adjacency_key = None
        self._cached_adjacency = None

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

    def _forward_semantic_context(
        self,
        edge_index: torch.Tensor,
        features: torch.Tensor,
        return_aux: bool = False,
    ):
        adjacency = self._adjacency(
            edge_index,
            int(features.shape[0]),
            features.dtype,
        )

        hidden = features
        aux = None

        for index, block in enumerate(self.blocks):

            if index == 0:

                # 1. Generate multi-hop representations.
                hop_features = block.encode_hops(
                    hidden, adjacency
                )

                # 2. Semantic-context disentanglement.
                hop_features, aux = self.semantic_context(
                    hop_features,
                    return_aux=return_aux,
                )

                # 3. Original Plain fusion.
                hidden = block.fuse_hops(hop_features)

            else:
                # Subsequent blocks remain unchanged.
                hidden = block(hidden, adjacency)

        return hidden, aux

    def forward(
        self,
        edge_index: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:

        if self.semantic_context is not None:
            hidden, _ = self._forward_semantic_context(
                edge_index,
                features,
                return_aux=False,
            )
            return hidden

        adjacency = self._adjacency(
            edge_index,
            int(features.shape[0]),
            features.dtype,
        )

        hidden = features

        for block in self.blocks:
            hidden = block(hidden, adjacency)

        return hidden

    def forward_with_aux(
        self,
        edge_index: torch.Tensor,
        features: torch.Tensor,
    ):
        if self.semantic_context is None:
            raise RuntimeError(
                "Semantic-context module is not enabled."
            )

        return self._forward_semantic_context(
            edge_index,
            features,
            return_aux=True,
        )
        
    def logits(self, edge_index: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self(edge_index, features))

    def make_optimizer(self) -> torch.optim.Optimizer:
        base_lr = self.config.learning_rate
        gates, backbone, nchs_gain = [], [], []
        for name, parameter in self.named_parameters():
            if name.endswith("detail_gates"):
                gates.append(parameter)
            elif name.endswith("nchs.raw_gain") and self.fusion_mode in ("nchs_gain2", "nchs_gain4"):
                nchs_gain.append(parameter)
            else:
                backbone.append(parameter)
        groups = [{"params": backbone, "lr": base_lr}]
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
