"""Pure-PyTorch sparse propagation and spectral hop fusion layers."""

from __future__ import annotations

import math
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def symmetric_adjacency(
edge_index: torch.Tensor,
node_count: int,
dtype: torch.dtype,
) -> torch.Tensor:
    """Build symmetric normalized adjacency D^-1/2 (A + I) D^-1/2."""

    # 1. 读取原始边，删除原有自环
    row, column = edge_index[0].long(), edge_index[1].long()
    keep = row != column
    edges = torch.stack((row[keep], column[keep]), dim=0)

    # 2. 转换为无向图：为每条边补充反向边
    reverse_edges = edges.flip(0)
    edges = torch.cat((edges, reverse_edges), dim=1)

    # 3. 去重，保证无向图为简单图，不重复计算边权
    edges = torch.unique(edges, dim=1)

    # 4. 添加自环，每个节点添加一次
    diagonal = torch.arange(node_count, device=edge_index.device)
    row = torch.cat((edges[0], diagonal))
    column = torch.cat((edges[1], diagonal))

    values = torch.ones(
        row.numel(),
        dtype=dtype,
        device=edge_index.device,
    )

    # 5. 构建稀疏邻接矩阵
    adjacency = torch.sparse_coo_tensor(
        torch.stack((row, column)),
        values,
        (node_count, node_count),
        device=edge_index.device,
    ).coalesce()

    # 6. 计算节点度
    indices = adjacency.indices()
    values = adjacency.values()

    degree = torch.zeros(
        node_count,
        dtype=dtype,
        device=edge_index.device,
    )
    degree.index_add_(0, indices[0], values)

    # 7. 对称归一化 D^-1/2 A D^-1/2
    inverse_sqrt = degree.clamp_min(1.).pow(-0.5)

    normalized = (
        inverse_sqrt[indices[0]]
        * values
        * inverse_sqrt[indices[1]]
    )

    return torch.sparse_coo_tensor(
        indices,
        normalized,
        adjacency.shape,
        device=edge_index.device,
    ).coalesce()

def _normalization(name: str, channels: int) -> nn.Module:
    if name == "layer":
        return nn.LayerNorm(channels)
    if name == "batch":
        return nn.BatchNorm1d(channels)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown normalization: {name}")


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown activation: {name}")


def feature_transform(
    in_channels: int,
    out_channels: int,
    dropout: float,
    normalization: str,
    activation: str,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_channels, out_channels),
        _normalization(normalization, out_channels),
        _activation(activation),
    )


class SparsePropagation(nn.Module):
    """Normalized propagation with the same learnable hop bias as the full model."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, adjacency: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(adjacency, features) + self.bias


class NCIFInteraction(nn.Module):
    """Node-adaptive interaction across hop representations."""

    def __init__(self, hops: int, width: int) -> None:
        super().__init__()
        self.token_count = hops + 1
        self.attn_channels = max(1, width // 4)
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, self.attn_channels, bias=False)
        self.key = nn.Linear(width, self.attn_channels, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.hop_bias = nn.Parameter(torch.zeros(self.token_count, self.token_count))
        self.gate = nn.Linear(width * 2, width)
        self.out = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, hops: torch.Tensor) -> torch.Tensor:
        if self.token_count == 1:
            return hops
        x = self.norm(hops)
        q = self.query(x)
        k = self.key(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.attn_channels)
        scores = scores + self.hop_bias
        diagonal = torch.eye(self.token_count, dtype=torch.bool, device=hops.device).unsqueeze(0)
        scores = scores.masked_fill(diagonal, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        message = torch.matmul(attention, self.value(x))
        gate = torch.sigmoid(self.gate(torch.cat([x, message], dim=-1)))
        return hops + gate * self.out(message)


class NodeContextHopSelection(nn.Module):
    """Node-context-guided residual selection of hop representations."""

    def __init__(self, hops: int, width: int, heads: int = 4, centered: bool = False) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.token_count = hops + 1
        self.heads = heads
        self.head_dim = width // heads
        self.centered = centered
        self.norm = nn.LayerNorm(width)
        self.context = nn.Linear(width * 2, width)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.hop_embedding = nn.Parameter(torch.empty(1, self.token_count, width))
        nn.init.normal_(self.hop_embedding, std=0.02)
        self.hop_bias = nn.Parameter(torch.zeros(heads, self.token_count))
        self.raw_gain = nn.Parameter(torch.zeros(heads, self.head_dim))
        self.last_attention: Optional[torch.Tensor] = None
        self.last_scale: Optional[torch.Tensor] = None

    def forward(self, hops: torch.Tensor) -> torch.Tensor:
        n, t, c = hops.shape
        x = self.norm(hops)
        pooled = x.mean(dim=1)
        context = self.context(torch.cat([x[:, 0], pooled], dim=-1))
        q = self.query(context).view(n, self.heads, self.head_dim)
        k = self.key(x + self.hop_embedding).view(
            n, t, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        scores = (q.unsqueeze(2) * k).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores + self.hop_bias.unsqueeze(0)
        attention = torch.softmax(scores, dim=-1)
        ratio = self.token_count * attention
        relative = ((ratio - 1.0) / max(self.token_count - 1, 1)
                    if self.centered else (ratio - 1.0) / (ratio + 1.0 + 1e-6))
        gain = torch.tanh(self.raw_gain).view(1, 1, self.heads, self.head_dim)
        scale = 1.0 + gain * relative.permute(0, 2, 1).unsqueeze(-1)
        scale = scale.reshape(n, t, c)
        self.last_attention = attention.detach()
        self.last_scale = scale.detach()
        return hops * scale


class NodeHopAggregation(nn.Module):
    """DAGNN-style node-wise hop retention before the existing fusion layer."""

    def __init__(self, hops: int, width: int) -> None:
        super().__init__()
        self.token_count = hops + 1
        self.score_transform = nn.Linear(width, width)
        self.score_vector = nn.Linear(width, 1, bias=False)
        self.hop_bias = nn.Parameter(torch.zeros(self.token_count, width))
        self.raw_lambda = nn.Parameter(torch.zeros(()))

    def forward(self, hops: torch.Tensor) -> torch.Tensor:
        scores = self.score_vector(torch.tanh(self.score_transform(hops) + self.hop_bias)).squeeze(-1)
        attention = torch.softmax(scores, dim=1)
        strength = torch.tanh(self.raw_lambda)
        relative = (self.token_count * attention - 1.0) / max(self.token_count - 1, 1)
        scale = 1.0 + strength * relative
        return hops * scale.unsqueeze(-1)


class NodeLevelFusion(nn.Module):
    """Learn a normalized set of scalar hop weights per node."""

    def __init__(self, width: int, hops: int = 1) -> None:
        super().__init__()
        self.width = width
        self.token_count = hops + 1
        self.gate = nn.Linear(self.token_count * width, 1 if hops == 1 else self.token_count)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        scores = self.gate(features)
        if self.token_count == 2:
            zero_hop, one_hop = features.split(self.width, dim=-1)
            alpha = scores.sigmoid()
            return alpha * zero_hop + (1 - alpha) * one_hop
        hops = features.reshape(features.shape[0], self.token_count, self.width)
        weights = scores.softmax(dim=-1)
        return (weights.unsqueeze(-1) * hops).sum(dim=1)

class NodeLevelFusionChannel(nn.Module):
    """
    Node-wise adaptive hop fusion with:
    1. Independent projection for each hop
    2. Independent attention scoring for each hop
    3. Cross-hop score interaction  [就是第一个点的那个自适应模块]
    """

    def __init__(self, width: int, hops: int = 1) -> None:
        super().__init__()

        self.width = width
        self.token_count = hops + 1

        # 1. 每个 Hop 独立的特征投影矩阵
        self.channel_weights = nn.ParameterList()

        # 2. 每个 Hop 独立的 Attention 打分向量
        self.att_vectors = nn.ParameterList()

        # 3. 每个 Hop 独立的 LayerNorm
        self.layer_norms = nn.ModuleList()

        for _ in range(self.token_count):
            self.channel_weights.append(
                nn.Parameter(torch.empty(width, width))
            )
            self.att_vectors.append(
                nn.Parameter(torch.empty(width, 1))
            )
            self.layer_norms.append(
                nn.LayerNorm(width)
            )

        # 4. Hop 之间的交互矩阵
        self.att_trans = nn.Parameter(
            torch.empty(self.token_count, self.token_count)
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        std_channel = 1.0 / math.sqrt(self.width)
        std_att_vec = 1.0
        std_att_trans = 1.0 / math.sqrt(self.token_count)

        for i in range(self.token_count):
            nn.init.uniform_(
                self.channel_weights[i],
                -std_channel,
                std_channel
            )
            nn.init.uniform_(
                self.att_vectors[i],
                -std_att_vec,
                std_att_vec
            )
            self.layer_norms[i].reset_parameters()

        nn.init.uniform_(
            self.att_trans,
            -std_att_trans,
            std_att_trans
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:

        # [N, K*D] -> [N, K, D]
        hops = features.reshape(
            features.shape[0],
            self.token_count,
            self.width
        )

        # 1. 每个 Hop 独立投影
        projected = [
            F.relu(
                hops[:, i, :] @ self.channel_weights[i]
            )
            for i in range(self.token_count)
        ]

        # 2. 每个 Hop 独立计算注意力分数
        channel_scores = torch.cat(
            [
                self.layer_norms[i](projected[i])
                @ self.att_vectors[i]
                for i in range(self.token_count)
            ],
            dim=1
        )  # [N, K]

        # 3. Hop 之间的注意力交互
        logits = (
            torch.sigmoid(channel_scores) @ self.att_trans
        ) / self.token_count

        # 4. 得到每个节点的 Hop 权重
        weights = torch.softmax(logits, dim=1)

        # 5. 加权融合
        projected = torch.stack(projected, dim=1)  # [N, K, D]

        mixed = self.token_count * (
            weights.unsqueeze(-1) * projected
        ).sum(dim=1)

        return mixed

class HopMixer(nn.Module):
    """Multi-hop fusion with plain, SFD and NCIF variants."""

    def __init__(
        self,
        base: nn.Module,
        hops: int,
        width: int,
        fusion_mode: str,
    ) -> None:
        super().__init__()
        self.base = base
        self.token_count = hops + 1
        self.width = width
        self.fusion_mode = fusion_mode
        self.nchs = None
        self.nha = None
        self.gpr_weights = None
        if fusion_mode == "sfd":
            self.detail_gates: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(hops, width)
            )
            self.ncif = None
        elif fusion_mode == "ncif":
            self.register_parameter("detail_gates", None)
            self.ncif = NCIFInteraction(hops, width)
        elif fusion_mode in ("nchs", "nchs_gain2", "nchs_gain4", "nchs_centered"):
            self.register_parameter("detail_gates", None)
            self.ncif = None
            self.nchs = NodeContextHopSelection(hops, width, heads=4, centered=fusion_mode == "nchs_centered")
        elif fusion_mode == "nha":
            self.register_parameter("detail_gates", None)
            self.ncif = None
            self.nha = NodeHopAggregation(hops, width)
        elif fusion_mode == "global_hop_scale":
            self.register_parameter("detail_gates", None)
            self.ncif = None
            self.gpr_weights = nn.Parameter(torch.ones(hops + 1))
        elif fusion_mode in ("plain", "plainNodefuse", "plainNodefuse_channel"):
            self.register_parameter("detail_gates", None)
            self.ncif = None
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")

    def coefficients(self) -> torch.Tensor:
        if self.detail_gates is None:
            return torch.zeros(
                self.token_count - 1,
                self.width,
                device=next(self.parameters(), torch.empty(0)).device,
            )
        return self.detail_gates.tanh()


    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Fuse already-generated hop features."""
        if self.nha is not None:
            hops = features.reshape(
                features.shape[0], self.token_count, self.width
            )
            return self.base(self.nha(hops).flatten(1))

        if self.gpr_weights is not None:
            hops = features.reshape(
                features.shape[0], self.token_count, self.width
            )
            weighted = hops * self.gpr_weights.view(1, -1, 1)
            return self.base(weighted.flatten(1))

        if self.nchs is not None:
            hops = features.reshape(
                features.shape[0], self.token_count, self.width
            )
            return self.base(self.nchs(hops).flatten(1))

        if self.ncif is not None:
            hops = features.reshape(
                features.shape[0], self.token_count, self.width
            )
            return self.base(self.ncif(hops).flatten(1))

        if self.detail_gates is None or self.token_count == 1:
            return self.base(features)

        hops = features.reshape(
            features.shape[0], self.token_count, self.width
        )
        detail = hops[:, 1:] - hops[:, :-1]
        refined = torch.cat(
            (
                hops[:, :1],
                hops[:, 1:]
                + self.coefficients().unsqueeze(0) * detail,
            ),
            dim=1,
        )
        return self.base(refined.flatten(1))

class MultiHopBlock(nn.Module):
    """Generate hop-specific features and fuse them into one representation."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        hops: int,
        fusion: str,
        spectral: bool,
        cache_hops: bool,
        pre_linear: bool,
        input_dropout: float,
        hidden_dropout: float,
        normalization: str,
        activation: str,
        fusion_mode: Optional[str] = None,
        cache_name: str = "default",
        row_normalize_features: bool = False,
    ) -> None:
        super().__init__()
        self.hops = hops
        self.hidden_channels = hidden_channels
        self.cache_hops = cache_hops
        self.cache_name = cache_name
        self.row_normalize_features = row_normalize_features
        self.pre_projection: Optional[nn.Module]
        if pre_linear and not cache_hops:
            self.pre_projection = feature_transform(
                in_channels,
                hidden_channels,
                input_dropout,
                normalization,
                activation,
            )
            hop_input = hidden_channels
            transform_dropout = hidden_dropout
        else:
            self.pre_projection = None
            hop_input = in_channels
            transform_dropout = input_dropout

        self.transforms = nn.ModuleList(
            feature_transform(
                hop_input,
                hidden_channels,
                transform_dropout,
                normalization,
                activation,
            )
            for _ in range(hops + 1)
        )
        self.propagations = nn.ModuleList(
            [] if cache_hops else [SparsePropagation(hop_input) for _ in range(hops)]
        )
        concatenated = hidden_channels * (hops + 1)
        mode = fusion_mode or ("sfd" if spectral else "plain")
        #  mode为plain等等  fusion为融合方式如拼接＋映射
        if mode == "plainNodefuse":  #  所以这支直接无fusion了 因为要节点级自适应融合
            base = NodeLevelFusion(hidden_channels, hops)
            self.out_channels = hidden_channels
        elif mode == "plainNodefuse_channel":
            base = NodeLevelFusionChannel(hidden_channels, hops)
            self.out_channels = hidden_channels
        elif fusion == "projected":
            base = feature_transform(
                concatenated,
                hidden_channels,
                hidden_dropout,
                normalization,
                activation,
            )
            self.out_channels = hidden_channels
        elif fusion == "raw":
            base = nn.Identity()
            self.out_channels = concatenated
        else:
            raise ValueError(f"Unknown fusion: {fusion}")
        self.mixer = HopMixer(base, hops, hidden_channels, mode)
        self._cache_key: Optional[Tuple[int, str, int]] = None
        self._cached_inputs: Optional[List[torch.Tensor]] = None

    def _cached_hop_inputs(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> List[torch.Tensor]:
        key = (features.data_ptr(), str(features.device), features.shape[0])
        if self._cache_key == key and self._cached_inputs is not None:
            return self._cached_inputs
        # 官方 Fast c-IGNN 风格：磁盘缓存
        root = Path(__file__).resolve().parents[3]
        digest = hashlib.sha256()
        for tensor in (features, adjacency.coalesce().indices(), adjacency.coalesce().values()):
            detached = tensor.detach().cpu().contiguous()
            digest.update(str(detached.dtype).encode("ascii"))
            digest.update(str(tuple(detached.shape)).encode("ascii"))
            digest.update(detached.numpy().tobytes())
        cache_dir = (
            root / "experiments" / "hop_cache" / self.cache_name
            / f"sym_selfloop_h{self.hops}_n{features.shape[0]}_d{features.shape[1]}_rn{int(self.row_normalize_features)}_{digest.hexdigest()}"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        current = features.detach()
        if self.row_normalize_features:
            current = F.normalize(current, p=2, dim=1)
        values = [current]
        for hop in range(1, self.hops + 1):
            cache_file = cache_dir / f"hop_{hop:03d}.pt"
            if cache_file.exists():
                current = torch.load(
                    cache_file,
                    map_location=features.device,
                )
            else:
                current = torch.sparse.mm(adjacency, current)
                torch.save(current.detach().cpu(), cache_file)
            values.append(current)
            if hop % 8 == 0 or hop == self.hops:
                print(
                    f"[Fast Cache] {self.cache_name}: "
                    f"{hop}/{self.hops}",
                    flush=True,
                )
        self._cache_key = key
        self._cached_inputs = values
        return values

    def _transformed_hops(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Generate the transformed 0-hop through K-hop representations."""
        if self.cache_hops:
            hop_inputs = self._cached_hop_inputs(features, adjacency)
        else:
            current = (
                self.pre_projection(features)
                if self.pre_projection is not None
                else features
            )
            hop_inputs = [current]
            for propagation in self.propagations:
                current = propagation(adjacency, current)
                hop_inputs.append(current)

        return [
            transform(value)
            for transform, value in zip(self.transforms, hop_inputs)
        ]

    def encode_hops(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Return transformed hop representations with shape [N, K+1, D]."""
        return torch.stack(
            self._transformed_hops(features, adjacency),
            dim=1,
        )

    def fuse_hops(self, hop_features: torch.Tensor) -> torch.Tensor:
        """Apply the block's existing fusion module to [N, K+1, D]."""
        return self.mixer(hop_features.flatten(start_dim=1))

    def forward(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        transformed = self._transformed_hops(features, adjacency)

        # Preserve the original concatenation and fusion path.
        return self.mixer(torch.cat(transformed, dim=1))


class SemanticContextDisentangler(nn.Module):
    """
    Separate self-semantic information from multi-hop context.
    """

    def __init__(
        self,
        hops: int,
        width: int,
        num_classes: int,
        gradient_mode: str = "isolated",
    ) -> None:
        super().__init__()
        if gradient_mode not in {"isolated", "anchored", "joint"}:
            raise ValueError(f"Unknown gradient_mode: {gradient_mode}")
        self.gradient_mode = gradient_mode

        # S_k = P_k(H_0)
        self.semantic_proj = nn.ModuleList([
            nn.Linear(width, width, bias=False)
            for _ in range(hops)
        ])

        # Zero initialization: initially C_k = H_k.
        for layer in self.semantic_proj:
            nn.init.zeros_(layer.weight)

        # Auxiliary context prediction heads.
        self.context_heads = nn.ModuleList([
            nn.Linear(width, num_classes)
            for _ in range(hops)
        ])

    def forward(
        self,
        hop_features: torch.Tensor,
        return_aux: bool = False,
    ):
        # [N, K+1, D]
        h0 = hop_features[:, 0, :]

        outputs = [h0]
        semantic_errors = []
        residual_ratios = []
        context_logits = []

        for k, hk in enumerate(
            hop_features[:, 1:, :].unbind(dim=1)
        ):
            # 1. Extract self-semantic component.
            semantic_input = h0 if self.gradient_mode == "joint" else h0.detach()
            semantic_part = self.semantic_proj[k](semantic_input)

            # 2. Remove the semantic-explainable component.
            context = (
                hk - semantic_part.detach()
                if self.gradient_mode == "isolated"
                else hk - semantic_part
            )

            outputs.append(context)

            if return_aux:
                target = hk if self.gradient_mode == "joint" else hk.detach()

                # Relative reconstruction error.
                error = (
                    (semantic_part - target).pow(2).mean(dim=-1)
                    / (target.pow(2).mean(dim=-1) + 1e-8)
                )

                semantic_errors.append(error)

                # Fraction of hop representation energy retained in C_k.
                residual_ratio = (
                    context.detach().pow(2).sum()
                    / target.pow(2).sum().clamp_min(1e-8)
                )
                residual_ratios.append(residual_ratio)

                # Predict neighborhood label distribution.
                context_logits.append(
                    self.context_heads[k](context)
                )

        refined = torch.stack(outputs, dim=1)

        if not return_aux:
            return refined, None

        aux = {
            "semantic_error": torch.stack(
                semantic_errors, dim=0
            ).mean(dim=0),
            "context_logits": context_logits,
            "residual_ratio": torch.stack(residual_ratios, dim=0),
        }

        return refined, aux
