"""End-to-end orbit features for the one-hop, non-preprojected Actor backbone."""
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
    if block.pre_projection is not None or block.cache_hops or block.hops != 1:
        raise ValueError("This experiment requires the standard Actor first block")
    width = structure.shape[1]
    if mode == "OrbitGate":
        block.mixer.base.orbit_bias = OrbitGate(structure).to(data.x.device)
    elif mode == "OrbitSelf":
        # Only the self transform receives [X,S]. Propagation still uses X.
        widen(block.transforms[0], width)
        block.transforms[0] = nn.Sequential(AppendFeatures(structure), block.transforms[0])
    elif mode in ("GDV", "OrbitConcat", "OrbitFull"):
        for transform in block.transforms:
            widen(transform, width)
        block.propagations[0] = SparsePropagation(data.num_features + width).to(data.x.device)
        data = replace(data, x=torch.cat((data.x, structure), dim=1))
    else:
        raise ValueError(mode)
    return data
