"""Orbit-derived descriptors in the exact COO order used by IGNN propagation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from .layers import symmetric_adjacency
from .orbit_relations import ppmi, relations, simple_graph


DIRECT = ("1-2", "2-1", "3-3", "4-5", "5-4", "5-5", "6-7", "7-6", "8-8",
          "9-11", "11-9", "10-10", "10-11", "11-10", "12-13", "13-12", "13-13", "14-14")
INDIRECT = ("1--1", "4--5", "5--4", "6--6", "8--8", "9--10", "10--9", "12--12", "4---4")
EDGE_VARIANTS = {
    "plainNodefuse_channel_AttrEdge": "AttrEdge",
    "plainNodefuse_channel_OrbitEdge18": "OrbitEdge-18",
    "plainNodefuse_channel_OrbitEdge": "OrbitEdge-27",
    "plainNodefuse_channel_OrbitEdgeShuffle": "OrbitEdge-Shuffle",
}


@dataclass
class EdgeFeatures:
    index: torch.Tensor
    descriptors: torch.Tensor

    def select(self, mode, seed):
        if mode == "OrbitEdge-27":
            return self.descriptors
        if mode == "OrbitEdge-18":
            return self.descriptors[:, :len(DIRECT)]
        if mode == "AttrEdge":
            return self.descriptors[:, :0]
        if mode != "OrbitEdge-Shuffle":
            raise ValueError(mode)
        # Permute undirected pairs jointly, with a random orientation per pair.
        row, col = self.index.numpy()
        row, col = row[row != col], col[row != col]
        fwd = np.flatnonzero(row < col)
        n = int(self.index.max()) + 1
        rev = np.searchsorted(row*n + col, col[fwd]*n + row[fwd])
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(fwd))
        flip = rng.integers(2, size=len(fwd)).astype(bool)
        perm = np.empty(len(row), dtype=np.int64)
        perm[fwd] = np.where(flip, rev[order], fwd[order])
        perm[rev] = np.where(flip, fwd[order], rev[order])
        return self.descriptors[torch.from_numpy(perm)]


def edge_cosines(counts, row, col):
    """Exact PPMI cosine only on requested pairs. A zero row contributes zero."""
    p = ppmi(counts)
    norm = np.sqrt(p.multiply(p).sum(axis=1).A1)
    p.data /= np.repeat(np.maximum(norm, 1e-12), np.diff(p.indptr))
    out = np.empty(len(row), dtype=np.float32)
    for start in range(0, len(row), 256):
        s = slice(start, start + 256)
        out[s] = p[row[s]].multiply(p[col[s]]).sum(axis=1).A1
    return out.clip(0, 1)


def load_edge_features(data, root, attributes_only=False):
    adjacency = symmetric_adjacency(data.edge_index.cpu(), data.num_nodes, torch.float32)
    index = adjacency.indices()
    row, col = index.numpy()
    row, col = row[row != col], col[row != col]
    if attributes_only:
        return EdgeFeatures(index, torch.empty((len(row), 0)))
    directory = Path(root) / "orbit_relations_v1" / data.name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "edge27_v1.npz"
    if path.exists():
        with np.load(path) as saved:
            if np.array_equal(saved["index"], index.numpy()):
                return EdgeFeatures(index, torch.from_numpy(saved["features"]))

    def source():
        keys = ("0-0",) + DIRECT + INDIRECT
        if all((directory / (k+".npz")).exists() for k in keys):
            a = sp.load_npz(directory / "0-0.npz")
            if a.shape == adjacency.shape and a.nnz == len(row) and np.all(a[row, col].A1 == 1):
                for k in DIRECT + INDIRECT:
                    yield k, sp.load_npz(directory / (k+".npz"))
                return
        yield from relations(simple_graph(data))

    values = {}
    upper = row < col
    # Opposite orientations have equal cosines, but distinct direct-role counts.
    rev = np.searchsorted(row*data.num_nodes + col, col[upper]*data.num_nodes + row[upper])
    for key, matrix in source():
        if key in DIRECT:
            values[key] = np.log1p(matrix[row, col].A1).astype(np.float32)
        elif key in INDIRECT:
            v = np.empty(len(row), dtype=np.float32)
            v[upper] = edge_cosines(matrix, row[upper], col[upper])
            v[rev] = v[upper]
            values[key] = v
    features = np.column_stack([values[k] for k in DIRECT + INDIRECT])
    with path.with_suffix(".tmp").open("wb") as out:
        np.savez(out, index=index.numpy(), features=features)
    path.with_suffix(".tmp").replace(path)
    return EdgeFeatures(index, torch.from_numpy(features))
