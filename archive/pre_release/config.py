"""Experiment configuration kept separate from model implementation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_EXPERIMENT_DIR = PROJECT_ROOT / "exp_results"

# Hidden27-QK, 2026-12-09. Each dataset uses its own (width, auxiliary LR
# multiplier). All three use the original unit-scale gated residual.
HIDDEN27_QK = {
    "roman-empire": (32, 1.0),
    "chameleon": (64, 2.0),
    "squirrel": (64, 2.0),
}

WEBKB = ("cornell", "texas", "wisconsin")
DATASETS = WEBKB + (
    "cora",
    "chameleon",
    "actor",
    "pubmed",
    "roman-empire",
    "squirrel",
    "photo",
    "amazon-ratings",
    "wikics",
    "flickr",
    "blogcatalog",
)


@dataclass(frozen=True)
class ModelConfig:
    """All tunable values needed to construct and train one backbone."""

    hidden_channels: int
    learning_rate: float
    spectral_learning_rate: float
    gate_lr_multiplier: float
    weight_decay: float
    hops: int
    layers: int
    patience: int
    normalization: str
    activation: str
    pre_linear: bool
    cache_hops: bool
    input_dropout: float
    hidden_dropout: float
    classifier_dropout: float
    fusion: str
    row_normalize_features: bool = False


def _setting(**values: object) -> ModelConfig:
    return ModelConfig(**values)  # type: ignore[arg-type]


MODEL_SETTINGS: Dict[str, ModelConfig] = {
    **dict.fromkeys((*WEBKB, "cora"), _setting(
        hidden_channels=64, learning_rate=.005, spectral_learning_rate=.005,
        gate_lr_multiplier=1., weight_decay=5e-4, hops=1, layers=1,
        patience=60, normalization="layer", activation="relu", pre_linear=False,
        cache_hops=False, input_dropout=.5, hidden_dropout=.5, classifier_dropout=.5,
        fusion="projected")),
    "chameleon": _setting(
        hidden_channels=128, learning_rate=.001, spectral_learning_rate=.0005,
        gate_lr_multiplier=.25, weight_decay=0.0001, hops=1, layers=5,
        patience=150, normalization="none", activation="none",
        pre_linear=True, cache_hops=False, input_dropout=.8,
        hidden_dropout=.3, classifier_dropout=.3, fusion="projected"),
    "actor": _setting(
        hidden_channels=512, learning_rate=.001, spectral_learning_rate=.0005,
        gate_lr_multiplier=.25, weight_decay=0., hops=1, layers=1,
        patience=100, normalization="layer", activation="relu",
        pre_linear=False, cache_hops=False, input_dropout=0.,
        hidden_dropout=.8, classifier_dropout=.9, fusion="projected"),
    "flickr": _setting(
        hidden_channels=512, learning_rate=.001, spectral_learning_rate=.001,
        gate_lr_multiplier=.25, weight_decay=5e-5, hops=1, layers=1,
        patience=100, normalization="layer", activation="relu",
        pre_linear=False, cache_hops=True, input_dropout=.8,
        hidden_dropout=.8, classifier_dropout=.9, fusion="projected"),
    "blogcatalog": _setting(
        hidden_channels=512, learning_rate=.001, spectral_learning_rate=.001,
        gate_lr_multiplier=.25, weight_decay=5e-5, hops=1, layers=1,
        patience=100, normalization="layer", activation="relu",
        pre_linear=True, cache_hops=False, input_dropout=.8,
        hidden_dropout=.8, classifier_dropout=.9, fusion="raw"),
    "pubmed": _setting(
        hidden_channels=128, learning_rate=.01, spectral_learning_rate=.01,
        gate_lr_multiplier=1., weight_decay=.0005, hops=6, layers=1,
        patience=100, normalization="none", activation="relu",
        pre_linear=False, cache_hops=True, input_dropout=.2,
        hidden_dropout=.5, classifier_dropout=.6, fusion="projected"),
    "roman-empire": _setting(
        hidden_channels=256, learning_rate=.01, spectral_learning_rate=.01,
        gate_lr_multiplier=4., weight_decay=5e-5, hops=1, layers=5,
        patience=200, normalization="batch", activation="relu",
        pre_linear=True, cache_hops=False, input_dropout=.5,
        hidden_dropout=.2, classifier_dropout=.4, fusion="raw"),
    "squirrel": _setting(
        hidden_channels=128, learning_rate=.005, spectral_learning_rate=.0025,
        gate_lr_multiplier=.25, weight_decay=0., hops=1, layers=3,
        patience=200, normalization="none", activation="relu",
        pre_linear=False, cache_hops=False, input_dropout=.8,
        hidden_dropout=.2, classifier_dropout=.8, fusion="raw",
        row_normalize_features=True),
    "photo": _setting(
        hidden_channels=512, learning_rate=.001, spectral_learning_rate=.001,
        gate_lr_multiplier=1., weight_decay=0., hops=3, layers=1,
        patience=150, normalization="batch", activation="relu",
        pre_linear=False, cache_hops=False, input_dropout=.5,
        hidden_dropout=.6, classifier_dropout=.2, fusion="raw"),
    "amazon-ratings": _setting(
        hidden_channels=512, learning_rate=.005, spectral_learning_rate=.005,
        gate_lr_multiplier=4., weight_decay=1e-5, hops=16, layers=1,
        patience=200, normalization="layer", activation="relu",
        pre_linear=True, cache_hops=True, input_dropout=0.,
        hidden_dropout=.8, classifier_dropout=.8, fusion="raw",
        row_normalize_features=True),
    "wikics": _setting(
        hidden_channels=512, learning_rate=.001, spectral_learning_rate=.001,
        gate_lr_multiplier=1., weight_decay=5e-5, hops=8, layers=1,
        patience=200, normalization="layer", activation="relu",
        pre_linear=True, cache_hops=True, input_dropout=.2,
        hidden_dropout=.5, classifier_dropout=.6, fusion="projected"),
    "toy": _setting(
        hidden_channels=16, learning_rate=.01, spectral_learning_rate=.01,
        gate_lr_multiplier=1., weight_decay=5e-4, hops=2, layers=1,
        patience=12, normalization="layer", activation="relu",
        pre_linear=False, cache_hops=True, input_dropout=.1,
        hidden_dropout=.2, classifier_dropout=.2, fusion="projected"),
}
