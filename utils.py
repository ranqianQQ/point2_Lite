"""Small reproducibility, metric and serialization helpers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable; using CPU instead of {requested}.")
        return torch.device("cpu")
    return torch.device(requested)


def accuracy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum()) == 0:
        raise ValueError("Cannot evaluate an empty split.")
    predicted = logits[mask].argmax(dim=-1)
    return float((predicted == labels[mask]).float().mean())


def macro_f1(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    targets = labels[mask]
    if targets.numel() == 0:
        raise ValueError("Cannot evaluate an empty split.")
    class_count = logits.shape[-1]
    predicted = logits[mask].argmax(dim=-1)
    correct = predicted == targets
    true_positives = torch.bincount(targets[correct], minlength=class_count)
    totals = (
        torch.bincount(predicted, minlength=class_count)
        + torch.bincount(targets, minlength=class_count)
    )
    return float((2.0 * true_positives / totals.clamp_min(1)).mean())


def split_fingerprint(masks: Iterable[torch.Tensor]) -> str:
    payload = b"".join(mask.detach().cpu().numpy().tobytes() for mask in masks)
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def mean_and_sample_std(values: Iterable[float]) -> Tuple[float, float]:
    data = list(values)
    if not data:
        raise ValueError("At least one value is required.")
    mean = sum(data) / len(data)
    if len(data) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in data) / (len(data) - 1)
    return mean, variance ** .5
