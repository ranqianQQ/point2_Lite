"""Exact induced orbit adjacencies on a simple undirected graph, up to four nodes."""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def simple_graph(data):
    i, j = data.edge_index.cpu().numpy()
    a = sp.csr_matrix((np.ones(len(i), np.int64), (i, j)), shape=(data.num_nodes,)*2)
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    return a


def relations(a):
    """Yield row role, graphlet distance (hyphens), column role and exact counts.

    For x,y partition neighbours into common C and exclusive X,Y (exclude x,y).
    The triangle incidence product counts edges internal to C. A^3 accounts
    for walks through X-Y, X-C, C-Y, C-C and, on edges, backtracks.
    """
    d = np.diff(a.indptr).astype(np.int64)
    w = a @ a
    t = a.multiply(w).tocsr()
    e, f = sp.triu(a, k=1).nonzero()
    inc = a[:, e].multiply(a[:, f]).tocsr()
    inside = inc @ inc.T
    cy_raw = a @ t
    common_degree = a.multiply(d).tocsr() @ a
    walks = w @ a
    yield from relations_from_products(a, w, t, inside, cy_raw, common_degree, walks)


def relations_from_products(a, w, t, inside, cy_raw, common_degree, walks, *, direct_only=False):
    """Direct graphlets only need the input products evaluated on edges."""
    d = np.diff(a.indptr).astype(np.int64)
    tri = t.sum(1).A1 // 2
    neighbor_degree = a @ d

    def pair(x, y, v):
        if v.min(initial=0) < 0:
            raise ArithmeticError("Negative induced orbit count")
        return sp.csr_matrix((v, (x, y)), shape=a.shape)

    def both(i, j, h, mat):
        yield str(i) + "-"*h + str(j), mat
        yield str(j) + "-"*h + str(i), mat.T.tocsr()

    yield "0-0", a
    for edge in (True, False):
        if edge:
            x, y = a.nonzero()
        else:
            x, y = w.nonzero()
            keep = (x != y) & (a[x, y].A1 == 0)
            x, y = x[keep], y[keep]
        k = w[x, y].A1
        dx, dy = d[x]-k-int(edge), d[y]-k-int(edge)
        cc = inside[x, y].A1
        cy = cy_raw[x, y].A1 - int(edge)*k - 2*cc
        xc = cy_raw[y, x].A1 - int(edge)*k - 2*cc
        outer = common_degree[x, y].A1 - 2*k - 2*cc - xc - cy
        if edge:
            xy = walks[x, y].A1 - d[x] - d[y] + 1 - xc - cy - 2*cc
            yy = tri[y] - k - cc - cy
            tail = neighbor_degree[y] - d[x] - common_degree[x, y].A1 - dy - 2*yy - cy - xy
            yield from both(1, 2, 1, pair(x, y, dy))
            yield "3-3", t
            yield from both(4, 5, 1, pair(x, y, tail))
            yield "5-5", pair(x, y, dx*dy - xy)
            yield from both(6, 7, 1, pair(x, y, dy*(dy-1)//2 - yy))
            yield "8-8", pair(x, y, xy)
            yield from both(9, 11, 1, pair(x, y, yy))
            yield "10-10", pair(x, y, outer)
            yield from both(10, 11, 1, pair(x, y, k*dy - cy))
            yield from both(12, 13, 1, pair(x, y, cy))
            yield "13-13", pair(x, y, k*(k-1)//2 - cc)
            yield "14-14", pair(x, y, cc)
            if direct_only:
                return
        else:
            yield "1--1", pair(x, y, k)
            yield from both(4, 5, 2, pair(x, y, k*dy - cy))
            yield "6--6", pair(x, y, outer)
            yield "8--8", pair(x, y, k*(k-1)//2 - cc)
            yield from both(9, 10, 2, pair(x, y, cy))
            yield "12--12", pair(x, y, cc)
    # Some endpoints at distance three inside a path have no common neighbour.
    path = walks - cy_raw - cy_raw.T + 2*inside
    path = (path - path.multiply(a)).tocsr()
    path.setdiag(0)
    path.eliminate_zeros()
    yield "4---4", path


def ppmi(counts):
    m = counts.astype(np.float64).tocsr()
    m.eliminate_zeros()
    if m.nnz:
        row = np.repeat(m.sum(1).A1, np.diff(m.indptr))
        col = m.sum(0).A1[m.indices]
        m.data = np.maximum(0, np.log(m.data * m.sum() / (row*col)))
        m.eliminate_zeros()
    return m.astype(np.float32)


def normalize(m):
    m = m.tocsr().astype(np.float32)
    s = m.sum(1).A1
    m.data *= np.repeat(np.divide(1., s, out=np.zeros_like(s), where=s>0), np.diff(m.indptr))
    return m


def role_similarity(m, limit=32):
    """Top cosine neighbours of PPMI rows, excluding self, without dense N x N storage."""
    m = m.tocsr()
    inv = 1. / np.maximum(np.sqrt(m.multiply(m).sum(1).A1), 1e-12)
    unit = m.multiply(inv[:, None]).tocsr()
    right = unit.T.tocsr()
    pieces = []
    for start in range(0, m.shape[0], 128):
        block = (unit[start:start+128] @ right).tocsr()
        for i, (lo, hi) in enumerate(zip(block.indptr, block.indptr[1:])):
            v = block.data[lo:hi]
            v[block.indices[lo:hi] == start+i] = 0
            if len(v) > limit:
                v[np.argpartition(v, -limit)[:-limit]] = 0
        block.eliminate_zeros()
        pieces.append(block)
    return normalize(sp.vstack(pieces))


class OrbitAuxiliary(nn.Module):
    """Signed, norm-bounded correction using only the projected self channel."""
    def __init__(self, operators, limit=.1):
        super().__init__()
        self.names = list(operators)
        self.limit = limit
        self.theta = nn.Parameter(torch.zeros(len(operators)))
        for i, m in enumerate(operators.values()):
            coo = m.tocoo()
            idx = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
            values = torch.from_numpy(coo.data.astype(np.float32))
            op = torch.sparse_coo_tensor(idx, values, coo.shape).coalesce()
            self.register_buffer(f"op{i}", op, persistent=False)
            self.register_buffer(f"active{i}", torch.from_numpy((np.diff(m.indptr)>0)[:, None]), persistent=False)

    def forward(self, base, own):
        radius = base.norm(dim=1, keepdim=True).detach()
        change = 0.
        for i, weight in enumerate(self.theta.tanh().unbind()):
            diff = torch.sparse.mm(getattr(self, f"op{i}"), own) - own
            scale = (radius / diff.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
            change = change + weight * (diff * scale) * getattr(self, f"active{i}")
        change = change * (self.limit / len(self.names))
        if not self.training:
            self.ratio = (change.norm(dim=1) / radius.flatten().clamp_min(1e-12)).detach()
        return base + change

    def diagnostics(self):
        return dict(operators=self.names, limit=self.limit,
                    coefficients=(self.theta.detach().tanh()*self.limit/len(self.names)).tolist(),
                    mean_ratio=self.ratio.mean().item(), max_ratio=self.ratio.max().item())
