"""End-to-end orbit features for one-hop IGNN blocks with or without input projection."""
from dataclasses import replace

import torch
from torch import nn

from .layers import SparsePropagation


def scale_structure(features, structure, train):
    """Match training RMS row norms after column standardization; leave X intact."""
    s_train = structure[train]
    std = s_train.std(0, unbiased=False)
    valid = std > 1e-8
    z = (structure - s_train.mean(0)) / torch.where(valid, std, torch.ones_like(std))
    z[:, ~valid] = 0
    scale = features[train].norm() / z[train].norm().clamp_min(1e-8)
    return z * scale


class AppendFeatures(nn.Module):
    def __init__(self, structure):
        super().__init__()
        self.register_buffer("structure", structure, persistent=False)

    def forward(self, x):
        return torch.cat((x, self.structure), dim=1)


class SelfStructureProjection(nn.Module):
    """Add the S part of [X,S]W only to the self path, sharing the original X projection."""
    def __init__(self, structure, projection):
        super().__init__()
        self.register_buffer("structure", structure, persistent=False)
        self.dropout = nn.Dropout(projection[0].p)
        linear = projection[1]
        self.mapping = nn.Linear(structure.size(1), linear.out_features, bias=False)
        bound = (linear.in_features + structure.size(1)) ** -0.5
        nn.init.uniform_(self.mapping.weight, -bound, bound)

    def forward(self, projected_x):
        return projected_x + self.mapping(self.dropout(self.structure))


class OrbitGate(nn.Module):
    """Use all relation embeddings to predict two node-specific hop logit offsets."""
    def __init__(self, structure):
        super().__init__()
        self.register_buffer("structure", structure, persistent=False)
        self.net = nn.Sequential(nn.Linear(structure.shape[1], 32), nn.ReLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, logits):
        out = logits + self.net(self.structure)
        if not self.training:
            self.shift = (out.softmax(1)[:, 1] - logits.softmax(1)[:, 1]).detach()
        return out

    def diagnostics(self):
        return {"mean_absolute_hop_shift": self.shift.abs().mean().item(),
                "mean_signed_hop_shift": self.shift.mean().item()}


@torch.no_grad()
def widen(transform, width):
    # Keep the initial weights on every original attribute and the original bias.
    old = transform[1]
    new = nn.Linear(old.in_features + width, old.out_features).to(old.weight)
    new.weight[:, :old.in_features].copy_(old.weight)
    new.bias.copy_(old.bias)
    transform[1] = new


def attach_features(model, data, structure, mode):
    block = model.blocks[0]
    if block.cache_hops or block.hops != 1:
        raise ValueError("Orbit features require a noncached one-hop first block")
    width = structure.shape[1]
    if mode == "OrbitGate":
        model.blocks[-1].mixer.base.orbit_bias = OrbitGate(structure).to(data.x.device)
    elif mode == "OrbitSelf":
        # Only the self transform receives [X,S]. Propagation still uses X.
        if block.pre_projection is None:
            widen(block.transforms[0], width)
            augment = AppendFeatures(structure)
        else:
            augment = SelfStructureProjection(structure, block.pre_projection).to(data.x.device)
        block.transforms[0] = nn.Sequential(augment, block.transforms[0])
    elif mode in ("GDV", "OrbitConcat", "OrbitFull"):
        if block.pre_projection is None:
            for transform in block.transforms:
                widen(transform, width)
            block.propagations[0] = SparsePropagation(data.num_features + width).to(data.x.device)
        else:
            widen(block.pre_projection, width)
        data = replace(data, x=torch.cat((data.x, structure), dim=1))
    else:
        raise ValueError(mode)
    return data
