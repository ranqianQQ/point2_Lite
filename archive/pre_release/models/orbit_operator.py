"""First-block propagation through separate directed graphlet orbit operators."""
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from .orbit_edges import DIRECT, INDIRECT
from .orbit_relations import normalize, relations, simple_graph

ORBIT_KEYS = ("0-0",) + DIRECT + INDIRECT
OPERATOR_VARIANTS = {
    "plainNodefuse_channel_OrbitOperator": "Node",
    "plainNodefuse_channel_OrbitOperatorMean": "Mean",
    "plainNodefuse_channel_OrbitOperatorGlobal": "Global",
    "plainNodefuse_channel_OrbitOperatorShuffle": "Shuffle",
    "plainNodefuse_channel_HopOperator": "Hop",
}
ABLATION_VARIANTS = {
    "plainNodefuse_channel_OrbitOperator" + mode: mode
    for mode in ("Aligned28", "Drop28", "Raw00", "Raw27", "Aligned00", "Aligned27")
}
CONTROL_VARIANTS = {
    "plainNodefuse_channel_OrbitOperator" + mode: mode
    for mode in ("AlignedShuffle27", "AlignedHop")
}
HIDDEN_VARIANTS = {
    "plainNodefuse_channel_OrbitHidden27": "Hidden27",
    "plainNodefuse_channel_OrbitHiddenShuffle27": "HiddenShuffle27",
}
ALL_OPERATORS = {**OPERATOR_VARIANTS, **ABLATION_VARIANTS, **CONTROL_VARIANTS, **HIDDEN_VARIANTS}
SHUFFLED = {"Shuffle", "AlignedShuffle27", "HiddenShuffle27"}


def relation_keys(mode):
    if mode in ("Hop", "AlignedHop"):
        return ("A^1", "A^2", "A^3")
    if mode.endswith("00"):
        return ("0-0",)
    if mode.endswith("27"):
        return ORBIT_KEYS[1:]
    return ORBIT_KEYS


def input_stage(mode, config):
    if mode in HIDDEN_VARIANTS.values():
        return "hidden"
    if not config.pre_linear or config.cache_hops:
        return "raw"
    if mode.startswith("Aligned"):
        return "projected"
    return "dropout" if mode == "Drop28" else "raw"


def operators(data, root, hop=False):
    a = simple_graph(data)
    if hop:
        # Use walk multiplicities at lengths 1, 2, 3. Only mask returns to self
        # after computing the full power, so later powers are not corrupted.
        power = a
        for k in range(1, 4):
            if k > 1:
                power = power @ a
            clean = power.copy()
            clean.setdiag(0)
            clean.eliminate_zeros()
            yield f"A^{k}", clean
        return
    folder = Path(root) / "orbit_relations_v1" / data.name
    if all((folder / f"{key}.npz").exists() for key in ORBIT_KEYS):
        cached = sp.load_npz(folder / "0-0.npz")
        if cached.shape == a.shape and (cached != a).nnz == 0:
            for key in ORBIT_KEYS:
                yield key, sp.load_npz(folder / f"{key}.npz")
            return
    yield from relations(a)


@dataclass
class PropagatedInputs:
    names: tuple
    values: Union[torch.Tensor, nn.Module]
    active: torch.Tensor
    stage: str = "raw"

    def to(self, device):
        return PropagatedInputs(self.names, self.values.to(device), self.active.to(device), self.stage)


def prepare_operator_inputs(data, root, mode, seed=42, *, config=None):
    """Cache P_r X for raw features, or P_r for a changing first-block input."""
    if config is None:
        from config import MODEL_SETTINGS
        config = MODEL_SETTINGS[data.name]
    stage = input_stage(mode, config)
    # The full packed COO exceeds VRAM on these dense high-order graphs.
    if mode == "Hidden27" and data.name in ("wikics", "photo", "blogcatalog", "flickr"):
        from .orbit_factored import FactoredOrbitBank
        bank = FactoredOrbitBank(simple_graph(data))
        return PropagatedInputs(relation_keys(mode), bank, bank.active, stage)
    x = sp.csr_matrix(data.x.detach().cpu().numpy()) if stage == "raw" else None
    order = np.arange(data.num_nodes)
    if mode in SHUFFLED:
        degree = np.diff(simple_graph(data).indptr)
        rng = np.random.default_rng(seed + 10000)
        for d in np.unique(degree):
            nodes = np.flatnonzero(degree == d)
            order[nodes] = rng.permutation(nodes)
        # Same conjugation P[order][:,order] for all selected relations.
        if x is not None:
            x = x[np.argsort(order)]
    names, values, masks = [], [], []
    expected = relation_keys(mode)
    for key, matrix in operators(data, root, hop=mode in ("Hop", "AlignedHop")):
        if key not in expected:
            continue
        matrix.eliminate_zeros()
        p = normalize(matrix)
        keep = np.diff(p.indptr)[order] > 0
        rows = order[keep]
        selected = p[rows]
        if x is not None:
            values.append(torch.from_numpy((selected @ x).toarray()))
        else:
            values.append(selected[:, order] if mode in SHUFFLED else selected)
        masks.append(keep)
        names.append(key)
    if tuple(names) != expected:
        raise ValueError("Incomplete propagation bank")
    if stage == "raw":
        packed = torch.cat(values)
    else:
        bank = sp.vstack(values, format="csr")
        # For live H0, use a dense product up to 512 MiB, including filtered Squirrel.
        dense_limit = 128 * 1024**2 if stage == "hidden" else 32_000_000
        if bank.shape[0] * bank.shape[1] <= dense_limit:
            packed = torch.from_numpy(bank.toarray())
        else:
            bank = bank.tocoo()
            indices = torch.from_numpy(np.stack((bank.row, bank.col))).long()
            packed = torch.sparse_coo_tensor(indices, torch.from_numpy(bank.data), bank.shape).coalesce()
    return PropagatedInputs(tuple(names), packed, torch.from_numpy(np.stack(masks)), stage)


class OrbitOperator(nn.Module):
    """Independent FiLM + GELU per relation, followed by masked relation fusion."""
    def __init__(self, inputs, hidden, mode, width=32, *, input_dim=None):
        super().__init__()
        self.mode = mode if mode in ("Mean", "Global") else "Node"
        self.stage = inputs.stage
        self.names = inputs.names
        if isinstance(inputs.values, nn.Module):
            self.values = inputs.values
        else:
            self.register_buffer("values", inputs.values, persistent=False)
        self.register_buffer("active", inputs.active, persistent=False)
        self.register_buffer("positions", inputs.active.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer("covered", inputs.active.any(0), persistent=False)
        self.project = nn.Linear(input_dim or inputs.values.size(1), width, bias=False)
        self.output = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden + width, hidden)
        self.gamma = nn.Parameter(torch.ones(len(self.names), 1, width))
        self.beta = nn.Parameter(torch.zeros(len(self.names), 1, width))
        if self.mode != "Mean":
            self.prior = nn.Parameter(torch.zeros(len(self.names), 1))
        if self.mode == "Node":
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
            self.score = nn.Linear(width, 1, bias=False)
            self.role = nn.Parameter(torch.zeros(len(self.names), 1, width))
        self._last = None

    def forward(self, x, main):
        # Relation-major layout. No cross-relation reduction before the nonlinearities.
        if self.stage == "raw":
            projected = self.project(self.values)
            node_features = None
        else:
            # Use the exact tensor from the main path, including its dropout mask.
            node_features = self.project(x)
            projected = (self.values(node_features) if isinstance(self.values, nn.Module)
                         else torch.mm(self.values, node_features))
        r, n = self.active.shape
        messages = projected.new_zeros(r*n, projected.size(1))
        messages.index_copy_(0, self.positions, projected)
        z = F.gelu(messages.view(r, n, -1)*self.gamma + self.beta)
        if self.mode == "Mean":
            weights = self.active.to(z.dtype) / self.active.sum(0).clamp_min(1)
        else:
            scores = self.prior.expand(r, n)
            if self.mode != "Global":
                q = self.query(self.project(x) if node_features is None else node_features)
                scores = scores + self.score(torch.tanh(q[None] + self.key(z) + self.role)).squeeze(-1)
            scores = scores.masked_fill(~self.active, torch.finfo(z.dtype).min)
            weights = scores.softmax(0) * self.active
        combined = (weights.unsqueeze(-1)*z).sum(0)
        gate = torch.sigmoid(self.gate(torch.cat((main, combined), dim=1)))
        change = gate * self.output(combined)
        if not self.training:
            self._last = (weights.detach(), gate.detach(), main.detach(), change.detach())
        return main + change

    @torch.no_grad()
    def diagnostics(self):
        weights, gate, main, change = self._last
        avg = weights.sum(1) / self.covered.sum().clamp_min(1)
        uniform = self.active.float() / self.active.sum(0).clamp_min(1)
        mass = (weights - uniform).abs().sum(0)*.5
        return dict(weights=dict(zip(self.names, avg.tolist())),
                    covered=int(self.covered.sum()), mean_active=self.active.sum(0).float().mean().item(),
                    mean_gate=gate.mean().item(), mean_tv_from_uniform=mass.mean().item(),
                    correction_norm_ratio=(change.norm()/main.norm().clamp_min(1e-12)).item())
