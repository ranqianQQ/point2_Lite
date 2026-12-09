"""Induced graphlet counts and normalized propagation matrices."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

NUM_RELATIONS = 27


@dataclass(frozen=True)
class GraphOperators:
    adjacency: torch.Tensor
    orbits: torch.Tensor
    active: torch.Tensor
    positions: torch.Tensor

    def to(self, device: torch.device) -> "GraphOperators":
        return GraphOperators(self.adjacency.to(device), self.orbits.to(device),
                              self.active.to(device), self.positions.to(device))


def orbit_counts(a: sp.csr_matrix):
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
    tri = t.sum(1).A1 // 2
    neighbor_degree = a @ d

    def pair(x, y, v):
        if v.min(initial=0) < 0:
            raise ArithmeticError("Negative induced orbit count")
        return sp.csr_matrix((v, (x, y)), shape=a.shape)

    def both(i, j, h, mat):
        yield str(i) + "-"*h + str(j), mat
        yield str(j) + "-"*h + str(i), mat.T.tocsr()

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
    path = path - sp.diags(path.diagonal(), format="csr")
    path.eliminate_zeros()
    yield "4---4", path


def sparse_tensor(matrix: sp.csr_matrix) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.stack((coo.row, coo.col))).long()
    values = torch.as_tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def build_operators(edges: np.ndarray, num_nodes: int) -> GraphOperators:
    """Pack nonempty rows in relation order so all orbits share one multiplication."""
    a = sp.csr_matrix((np.ones(len(edges), dtype=np.int64), edges.T),
                      shape=(num_nodes, num_nodes))
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)

    adjacency = sparse_tensor(a + sp.eye(num_nodes, format="csr"))
    i, j = adjacency.indices()
    inv = torch.bincount(i, minlength=num_nodes).float().pow(-0.5)
    adjacency = torch.sparse_coo_tensor(adjacency.indices(), inv[i] * inv[j], a.shape).coalesce()

    rows, masks = [], []
    for _, counts in orbit_counts(a):
        counts.eliminate_zeros()
        matrix = counts.astype(np.float32)
        sums = matrix.sum(axis=1).A1
        active = sums > 0
        scale = np.divide(1.0, sums, out=np.zeros_like(sums), where=active)
        matrix.data *= np.repeat(scale, np.diff(matrix.indptr))
        rows.append(matrix[active])
        masks.append(active)

    packed = sp.vstack(rows, format="csr")
    # Use a dense product when the packed float32 matrix fits in 512 MiB.
    if packed.shape[0] * num_nodes <= 128 * 1024**2:
        orbits = torch.from_numpy(packed.toarray()).float()
    else:
        orbits = sparse_tensor(packed)
    active = torch.from_numpy(np.stack(masks))
    positions = active.flatten().nonzero().flatten()
    return GraphOperators(adjacency, orbits, active, positions)
