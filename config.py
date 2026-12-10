"""Dataset-specific settings for Hidden27-QK."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    graph_file: str
    hidden_dim: int
    orbit_dim: int
    depth: int
    learning_rate: float
    orbit_lr_multiplier: float
    weight_decay: float
    patience: int
    input_dropout: float
    hidden_dropout: float
    classifier_dropout: float
    pre_project: bool = True
    batch_norm: bool = False
    relu: bool = True
    normalize_features: bool = False
    hops: int = 1


CONFIGS = {
    "roman-empire": Config(
        graph_file="roman_empire.npz",
        hidden_dim=256, orbit_dim=32, depth=5,
        learning_rate=0.01, orbit_lr_multiplier=1.0, weight_decay=5e-5, patience=200,
        input_dropout=0.5, hidden_dropout=0.2, classifier_dropout=0.4,
        batch_norm=True,
    ),
    "chameleon": Config(
        graph_file="chameleon_filtered_directed.npz",
        hidden_dim=128, orbit_dim=64, depth=5,
        learning_rate=0.001, orbit_lr_multiplier=2.0, weight_decay=1e-4, patience=150,
        input_dropout=0.8, hidden_dropout=0.3, classifier_dropout=0.3,
        relu=False,
    ),
    "squirrel": Config(
        graph_file="squirrel_filtered_directed.npz",
        hidden_dim=128, orbit_dim=64, depth=3,
        learning_rate=0.005, orbit_lr_multiplier=2.0, weight_decay=0.0, patience=200,
        input_dropout=0.8, hidden_dropout=0.2, classifier_dropout=0.8,
        pre_project=False, normalize_features=True,
    ),
}
