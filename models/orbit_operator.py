"""First-block propagation through separate directed graphlet orbit operators."""
from dataclasses import dataclass
from pathlib import Path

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
    values: torch.Tensor
    active: torch.Tensor

    def to(self, device):
        return PropagatedInputs(self.names, self.values.to(device), self.active.to(device))


def prepare_operator_inputs(data, root, mode, seed=42):
    """Pack only active rows of P_r X. P_r (X W) = (P_r X) W for fixed raw X."""
    x = sp.csr_matrix(data.x.detach().cpu().numpy())
    order = np.arange(data.num_nodes)
    if mode == "Shuffle":
        degree = np.diff(simple_graph(data).indptr)
        rng = np.random.default_rng(seed + 10000)
        for d in np.unique(degree):
            nodes = np.flatnonzero(degree == d)
            order[nodes] = rng.permutation(nodes)
        # Same conjugation P[order][:,order] for all 28 relations.
        x = x[np.argsort(order)]
    names, values, masks = [], [], []
    for key, matrix in operators(data, root, hop=mode == "Hop"):
        matrix.eliminate_zeros()
        p = normalize(matrix)
        keep = np.diff(p.indptr)[order] > 0
        rows = order[keep]
        values.append(torch.from_numpy((p[rows] @ x).toarray()))
        masks.append(keep)
        names.append(key)
    if len(names) != (3 if mode == "Hop" else 28):
        raise ValueError("Incomplete propagation bank")
    return PropagatedInputs(tuple(names), torch.cat(values), torch.from_numpy(np.stack(masks)))


class OrbitOperator(nn.Module):
    """Independent FiLM + GELU per relation, followed by masked relation fusion."""
    def __init__(self, inputs, hidden, mode, width=32):
        super().__init__()
        self.mode = mode
        self.names = inputs.names
        self.register_buffer("values", inputs.values, persistent=False)
        self.register_buffer("active", inputs.active, persistent=False)
        self.register_buffer("positions", inputs.active.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer("covered", inputs.active.any(0), persistent=False)
        self.project = nn.Linear(inputs.values.size(1), width, bias=False)
        self.output = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden + width, hidden)
        self.gamma = nn.Parameter(torch.ones(len(self.names), 1, width))
        self.beta = nn.Parameter(torch.zeros(len(self.names), 1, width))
        if mode != "Mean":
            self.prior = nn.Parameter(torch.zeros(len(self.names), 1))
        if mode in ("Node", "Shuffle", "Hop"):
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
            self.score = nn.Linear(width, 1, bias=False)
            self.role = nn.Parameter(torch.zeros(len(self.names), 1, width))
        self._last = None

    def forward(self, x, main):
        # Relation-major layout. No cross-relation reduction before the nonlinearities.
        projected = self.project(self.values)
        r, n = self.active.shape
        messages = projected.new_zeros(r*n, projected.size(1))
        messages.index_copy_(0, self.positions, projected)
        z = F.gelu(messages.view(r, n, -1)*self.gamma + self.beta)
        if self.mode == "Mean":
            weights = self.active.to(z.dtype) / self.active.sum(0).clamp_min(1)
        else:
            scores = self.prior.expand(r, n)
            if self.mode != "Global":
                q = self.query(self.project(x))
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
