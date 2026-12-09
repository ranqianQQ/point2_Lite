"""Load the node features, graph operators and ten fixed node splits."""
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from config import CONFIGS, ROOT
from models.orbits import GraphOperators, build_operators


@dataclass(frozen=True)
class Dataset:
    features: torch.Tensor
    labels: torch.Tensor
    operators: GraphOperators
    masks: torch.Tensor

    @property
    def num_classes(self) -> int:
        return int(self.labels.max()) + 1


def load_dataset(name: str, root: Path = ROOT / "data") -> Dataset:
    config = CONFIGS[name]
    with np.load(root / config.graph_file, allow_pickle=False) as graph:
        features = torch.as_tensor(graph["node_features"], dtype=torch.float32)
        labels = torch.as_tensor(graph["node_labels"], dtype=torch.long)
        edges = graph["edges"].astype(np.int64, copy=False)
    if config.normalize_features:
        features = F.normalize(features, p=2, dim=1)

    # The distributed .npy files contain pickled lists of node indices.
    path = root / "random_splits" / "fixed_splits" / f"{name}_critical-48-32-splitsx10.npy"
    with path.open("rb") as handle:
        splits = pickle.load(handle)
    masks = torch.zeros(10, 3, len(labels), dtype=torch.bool)
    for i in range(10):
        for j, key in enumerate(("train", "valid", "test")):
            masks[i, j, torch.as_tensor(splits[i][key], dtype=torch.long)] = True
    if not masks.any(dim=2).all() or not (masks.sum(dim=1) == 1).all():
        raise ValueError(f"Each split must partition the nodes into three nonempty sets for {name}")

    return Dataset(features, labels, build_operators(edges, len(labels)), masks)
