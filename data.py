"""Local graph loaders and deterministic fixed-split handling."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from config import DEFAULT_DATA_DIR, WEBKB


@dataclass
class GraphData:
    """The minimal full-batch graph representation used by this project."""

    name: str
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])

    @property
    def num_classes(self) -> int:
        return int(self.y.max()) + 1

    def to(self, device: torch.device) -> "GraphData":
        return GraphData(
            self.name,
            self.x.to(device),
            self.y.to(device),
            self.edge_index.to(device),
        )


SPLIT_FILES: Dict[str, str] = {
    "chameleon": "chameleon_critical-48-32-splitsx10.npy",
    "actor": "actor_pyg-48-32-splitsx10.npy",
    "pubmed": "pubmed_pyg-48-32-splitsx10.npy",
    "roman-empire": "roman-empire_critical-48-32-splitsx10.npy",
    "squirrel": "squirrel_critical-48-32-splitsx10.npy",
    "photo": "photo_pyg-48-32-splitsx10.npy",
    "amazon-ratings": "amazon-ratings_critical-48-32-splitsx10.npy",
    "wikics": "wikics_pyg-48-32-splitsx10.npy",
    "flickr": "flickr_cola-48-32-splitsx10.npy",
    "blogcatalog": "blogcatalog_cola-48-32-splitsx10.npy",
}


def _tensor_graph(
    name: str,
    features: np.ndarray,
    labels: np.ndarray,
    edges: np.ndarray,
) -> GraphData:
    edge_array = np.asarray(edges, dtype=np.int64)
    if edge_array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional edge array, got {edge_array.shape}.")
    if edge_array.shape[0] != 2:
        edge_array = edge_array.T
    return GraphData(
        name=name,
        x=torch.from_numpy(np.asarray(features, dtype=np.float32)),
        y=torch.from_numpy(np.asarray(labels, dtype=np.int64)),
        edge_index=torch.from_numpy(np.ascontiguousarray(edge_array)),
    )


def _load_array_graph(name: str, path: Path) -> GraphData:
    with np.load(path, allow_pickle=False) as archive:
        graph = _tensor_graph(
            name,
            archive["node_features"],
            archive["node_labels"],
            archive["edges"],
        )

    # Match official IGNN preprocessing.
    # Squirrel requires row-wise L2 normalization.
    if name == "squirrel":
        graph.x = F.normalize(graph.x, p=2, dim=1)

    return graph


def _load_actor(path: Path) -> GraphData:
    feature_file = path / "out1_node_feature_label.txt"
    edge_file = path / "out1_graph_edges.txt"
    rows = feature_file.read_text(encoding="utf-8").splitlines()[1:]
    parsed = [line.split("\t") for line in rows]
    node_count = len(parsed)
    feature_count = 1 + max(
        int(index) for row in parsed for index in row[1].split(",")
    )
    features = np.zeros((node_count, feature_count), dtype=np.float32)
    labels = np.empty(node_count, dtype=np.int64)
    for node_text, indices_text, label_text in parsed:
        node = int(node_text)
        features[node, np.fromstring(indices_text, sep=",", dtype=np.int64)] = 1.
        labels[node] = int(label_text)
    edges = np.loadtxt(edge_file, dtype=np.int64, delimiter="\t", skiprows=1)
    return _tensor_graph("actor", features, labels, edges)


def _load_cola(name: str, path: Path) -> GraphData:
    dataset = sio.loadmat(path, variable_names=("Network", "Attributes", "Label"))
    adjacency = dataset["Network"].tocoo()
    edges = np.stack((adjacency.row, adjacency.col))
    features = dataset["Attributes"].astype(np.float32).toarray()
    labels = dataset["Label"].ravel().astype(np.int64) - 1
    return _tensor_graph(name, features, labels, edges)


def _load_photo(path: Path) -> GraphData:
    with np.load(path, allow_pickle=False) as archive:
        adjacency = sp.csr_matrix(
            (archive["adj_data"], archive["adj_indices"], archive["adj_indptr"]),
            shape=tuple(archive["adj_shape"]),
        ).tocoo()
        attributes = sp.csr_matrix(
            (archive["attr_data"], archive["attr_indices"], archive["attr_indptr"]),
            shape=tuple(archive["attr_shape"]),
        )
        edges = np.stack((adjacency.row, adjacency.col), axis=1)
        return _tensor_graph(
            "photo", attributes.toarray(), archive["labels"], edges
        )


def _read_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def _load_planetoid(name: str, path: Path) -> GraphData:
    prefix = path / f"ind.{name}"
    x, y, tx, ty, allx, ally, graph = (
        _read_pickle(Path(f"{prefix}.{suffix}"))
        for suffix in ("x", "y", "tx", "ty", "allx", "ally", "graph")
    )
    test_index = np.loadtxt(
        Path(f"{prefix}.test.index"), dtype=np.int64
    ).reshape(-1)
    sorted_test_index = np.sort(test_index)
    features = sp.vstack((allx, tx)).tolil()
    features[test_index, :] = features[sorted_test_index, :]
    one_hot = np.vstack((ally, ty))
    one_hot[test_index, :] = one_hot[sorted_test_index, :]
    labels = one_hot.argmax(axis=1)
    sources, targets = [], []
    for source, neighbours in graph.items():
        sources.extend([source] * len(neighbours))
        targets.extend(neighbours)
    edges = np.stack((sources, targets), axis=1)
    return _tensor_graph(name, features.toarray(), labels, edges)


def _load_wikics(root: Path) -> GraphData:
    converted = root / "wikics.npz"
    if not converted.exists():
        raise FileNotFoundError(f"Missing converted WikiCS data: {converted}")
    with np.load(converted, allow_pickle=False) as archive:
        return _tensor_graph(
            "wikics", archive["x"], archive["y"], archive["edge_index"]
        )


def _toy_graph() -> GraphData:
    generator = torch.Generator().manual_seed(2026)
    node_count, feature_count, class_count = 120, 12, 3
    labels = torch.arange(node_count) % class_count
    prototypes = torch.randn(class_count, feature_count, generator=generator)
    features = prototypes[labels] + .35 * torch.randn(
        node_count, feature_count, generator=generator
    )
    source = torch.arange(node_count).repeat_interleave(4)
    offsets = torch.tensor([1, -1, 3, -3]).repeat(node_count)
    target = (source + offsets) % node_count
    return GraphData("toy", features.float(), labels.long(), torch.stack((source, target)))


def load_graph(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> GraphData:
    """Load one supported graph without framework-specific data containers."""
    data_dir = Path(data_dir)
    if name in WEBKB:
        root = data_dir / "webkb" / name
        with (root / "out1_node_feature_label.txt").open(encoding="utf-8") as handle:
            next(handle)
            rows = sorted((line.split() for line in handle if line.strip()), key=lambda row: int(row[0]))
        if any(int(row[0]) != node for node, row in enumerate(rows)):
            raise ValueError(f"Non-contiguous node IDs in {name}")
        features = np.stack([np.fromstring(row[1], sep=",", dtype=np.float32) for row in rows])
        labels = np.array([int(row[2]) for row in rows])
        edges = np.loadtxt(root / "out1_graph_edges.txt", dtype=np.int64, skiprows=1)
        return _tensor_graph(name, features, labels, edges)
    if name == "toy":
        return _toy_graph()
    array_files = {
        "chameleon": "chameleon_filtered_directed.npz",
        "squirrel": "squirrel_filtered_directed.npz",
        "roman-empire": "roman_empire.npz",
        "amazon-ratings": "amazon_ratings.npz",
    }
    if name in array_files:
        return _load_array_graph(name, data_dir / array_files[name])
    if name == "actor":
        return _load_actor(data_dir / "actor" / "raw")
    if name == "flickr":
        return _load_cola(name, data_dir / "flickr" / "raw" / "Flickr.mat")
    if name == "blogcatalog":
        return _load_cola(name, data_dir / "blogcatalog" / "raw" / "BlogCatalog.mat")
    if name == "photo":
        return _load_photo(data_dir / "photo" / "raw" / "amazon_electronics_photo.npz")
    if name in ("pubmed", "cora"):
        return _load_planetoid(name, data_dir / name / "raw")
    if name == "wikics":
        return _load_wikics(data_dir)
    raise ValueError(f"Unsupported dataset: {name}")


def _indices_to_mask(indices: np.ndarray, node_count: int) -> torch.Tensor:
    mask = torch.zeros(node_count, dtype=torch.bool)
    mask[torch.from_numpy(np.asarray(indices, dtype=np.int64))] = True
    return mask


def _toy_split(node_count: int, split: int) -> Tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(8100 + split)
    order = torch.randperm(node_count, generator=generator)
    train_end = int(.48 * node_count)
    valid_end = train_end + int(.32 * node_count)
    masks = []
    for indices in (order[:train_end], order[train_end:valid_end], order[valid_end:]):
        mask = torch.zeros(node_count, dtype=torch.bool)
        mask[indices] = True
        masks.append(mask)
    return tuple(masks)


def load_split(
    name: str,
    split: int,
    node_count: int,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load the exact 48/32/20 fixed split used by the full experiment."""
    if not 0 <= split < 10:
        raise ValueError("split must be between 0 and 9")
    if name in WEBKB or name == "cora":
        root = Path(data_dir) / "webkb" if name in WEBKB else Path(data_dir)
        path = root / name / f"{name}_split_0.6_0.2_{split}.npz"
        with np.load(path, allow_pickle=False) as z:
            masks = tuple(torch.from_numpy(z[k]) for k in ("train_mask", "val_mask", "test_mask"))
        if any(m.shape != (node_count,) or not m.any() or not torch.all((m == 0) | (m == 1)) for m in masks):
            raise ValueError(f"Invalid mask in {path}")
        assigned = torch.stack(masks).sum(0)
        # The published Cora masks cover its largest connected component.
        if assigned.max() > 1 or (name in WEBKB and assigned.min() != 1):
            raise ValueError(f"Invalid fixed split in {path}")
        return tuple(mask.bool() for mask in masks)
    if name == "toy":
        return _toy_split(node_count, split)  # type: ignore[return-value]
    path = Path(data_dir) / "random_splits" / "fixed_splits" / SPLIT_FILES[name]
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    record = payload[split]
    return (
        _indices_to_mask(record["train"], node_count),
        _indices_to_mask(record["valid"], node_count),
        _indices_to_mask(record["test"], node_count),
    )
