"""Exact Hidden27 products for the large-graph runner, without materializing A² or A³."""
import numpy as np
import scipy.sparse as sp
import torch
from numba import njit
from torch import nn

from .orbit_edges import DIRECT, INDIRECT
from .orbit_factored import FactoredOrbitBank, _FixedMM, _csr
from .orbit_relations import normalize, relations_from_products


@njit(cache=True)
def _rows(ptr, col, start, stop, scratch, edge, offsets):
    # For each root u, count its two-hop walks once. Only repeated non-edge
    # endpoints and the original edges require stored nonlinear corrections.
    adjacent, marked, common, inside, touched = scratch
    triangle, clique, at, ada, aaa = edge
    extra = [(0, 0, 0)]
    for u in range(start, stop):
        size = 0
        for p in range(ptr[u], ptr[u+1]):
            adjacent[col[p]] = p + 1
        for p in range(ptr[u], ptr[u+1]):
            v = col[p]
            dv = ptr[v+1] - ptr[v]
            for j in range(ptr[v], ptr[v+1]):
                w = col[j]
                if common[w] == 0:
                    touched[size] = w
                    size += 1
                common[w] += 1
                marked[w] = v + 1
                if adjacent[w]:
                    ada[adjacent[w]-1] += dv
            # Each edge vw within N(u) contributes once to every common
            # endpoint y of v and w. This is the triangle incidence product.
            for j in range(ptr[v], ptr[v+1]):
                w = col[j]
                dw = ptr[w+1] - ptr[w]
                if not adjacent[w] or dv < dw or (dv == dw and v < w):
                    continue
                count = 0
                for k in range(ptr[w], ptr[w+1]):
                    y = col[k]
                    if marked[y] == v + 1:
                        count += 1
                        inside[y] += 1
                at[p] += count
                at[adjacent[w]-1] += count
        for p in range(ptr[u], ptr[u+1]):
            v = col[p]
            triangle[p] = common[v]
            clique[p] = inside[v]
            for j in range(ptr[v], ptr[v+1]):
                aaa[p] += common[col[j]]
        for j in range(size):
            y = touched[j]
            k = common[y]
            if y != u and not adjacent[y] and k > 1:
                extra.append((y, k*(k-1)//2, inside[y]))
            common[y] = inside[y] = 0
        offsets[u+1] = offsets[start] + len(extra) - 1
        for p in range(ptr[u], ptr[u+1]):
            adjacent[col[p]] = 0
    return np.asarray(extra, dtype=np.int64)[1:]


def _products(a):
    n = a.shape[0]
    scratch = np.zeros((5, n), dtype=np.int32)
    edge = np.zeros((5, a.nnz), dtype=np.int64)
    offsets = np.zeros(n+1, dtype=np.int64)
    chunks = []
    for start in range(0, n, 8192):
        chunk = _rows(a.indptr, a.indices, start, min(n, start+8192), scratch, edge, offsets)
        chunks.append((chunk[:, 0].astype(np.int32), chunk[:, 1].copy(), chunk[:, 2].copy()))
    indices, pairs, inside = (np.concatenate(parts) for parts in zip(*chunks))
    cycles = sp.csr_matrix((pairs, indices, offsets), shape=a.shape)
    internal = sp.csr_matrix((inside, indices.copy(), offsets.copy()), shape=a.shape)
    internal.eliminate_zeros()
    t, cc, c, degree_edges, walks = (
        sp.csr_matrix((values, a.indices, a.indptr), shape=a.shape) for values in edge
    )
    # setdiag/eliminate_zeros can mutate shared CSR indices, so use fresh sums.
    diag = sp.diags(t.sum(1).A1, format="csr", dtype=np.int64)
    c = c + diag
    walks = walks + diag
    degree_edges = degree_edges + sp.diags(a @ np.diff(a.indptr).astype(np.int64),
                                           format="csr", dtype=np.int64)
    return t, cc, c, degree_edges, walks, cycles, internal


class _Map(nn.Module):
    def __init__(self, m, training, symmetric=True, dtype=np.float64):
        super().__init__()
        self.register_buffer("mat", _csr(m, dtype), persistent=False)
        transpose = _csr(m.T, dtype) if training and not symmetric else None
        self.register_buffer("transpose", transpose, persistent=False)

    def forward(self, x):
        return _FixedMM.apply(x, self.mat, self.mat if self.transpose is None else self.transpose)


class LargeBank(nn.Module):
    """Reuse Hidden27's exact direct counts and factored nine indirect operators."""
    _indirect = FactoredOrbitBank._indirect

    def __init__(self, a, training):
        super().__init__()
        a = a.astype(np.int64, copy=False)
        a.sort_indices()
        t, cc, c, degree_edges, walks, pairs, internal = _products(a)
        self.direct = nn.ModuleList()
        active = []
        for key, matrix in relations_from_products(a, t, t, cc, c, degree_edges, walks,
                                                   direct_only=True):
            if key == "0-0":
                continue
            assert key == DIRECT[len(active)]
            # t shares its sparsity pattern with a.
            matrix = matrix.copy() if key == "3-3" else matrix
            matrix.eliminate_zeros()
            active.append(np.diff(matrix.indptr) > 0)
            self.direct.append(_Map(normalize(matrix), training, False, np.float32))
        del cc, matrix
        self.a = _Map(a, training)
        self.t = _Map(t.copy(), training)
        self.c = _Map(c, training, False)
        self.ct = _Map(c.T, training, False)
        self.degree_edges = _Map(degree_edges, training)
        self.walk_edges = _Map(walks, training)
        self.cycles = _Map(pairs, training)
        self.inside = _Map(internal, training)
        self.register_buffer("degree", torch.from_numpy(np.diff(a.indptr)[:, None]).double())
        totals = self._indirect(torch.ones((a.shape[0], 1), dtype=torch.float64))
        self.register_buffer("scale", totals.clamp_min(1).reciprocal())
        mask = torch.cat((torch.from_numpy(np.stack(active)), totals.view(len(INDIRECT), -1) > 0))
        self.register_buffer("active", mask)

    def forward(self, x):
        indirect = self._indirect(x.double()).mul_(self.scale).float()
        return [op(x) for op in self.direct] + list(indirect.chunk(len(INDIRECT)))
