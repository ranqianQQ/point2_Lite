"""Fit the point2 class correction on frozen node-fusion embeddings."""

import copy
import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from data import GraphData
from models import GraphFusionModel
from models.compatibility import GlobalClassCorrection, estimate_class_compatibility
from utils import accuracy, seed_everything


def fit_correction(
    model: GraphFusionModel,
    embeddings: torch.Tensor,
    adjacency: torch.Tensor,
    data: GraphData,
    masks: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    seed: int,
    max_epochs: int,
    patience: int,
    use_context: bool = True,
    matrix_mode: str = "learned",
    seed_labels: bool = True,
) -> Tuple[GlobalClassCorrection, Dict[str, object]]:
    seed_everything(seed)
    model.classifier.eval()
    evidence_mask = masks[0] if seed_labels else torch.zeros_like(masks[0])
    with torch.no_grad():
        initial = model.classifier(embeddings)
        matrix, diagnostics = estimate_class_compatibility(
            initial, data.edge_index, data.y, evidence_mask
        )
        if matrix_mode == "identity":
            matrix = torch.eye(matrix.shape[0], device=matrix.device)
    correction = GlobalClassCorrection(matrix).to(embeddings.device)
    if matrix_mode in ("fixed", "identity"):
        correction.matrix_residual.requires_grad_(False)
    elif matrix_mode != "learned":
        raise ValueError(f"Unknown matrix mode {matrix_mode}")
    optimizer = torch.optim.Adam(
        [
            {
                "params": model.classifier.parameters(),
                "lr": model.config.spectral_learning_rate * .1,
            },
            {"params": correction.parameters(), "lr": .01},
        ],
        weight_decay=model.config.weight_decay,
    )
    best_value, best_epoch, best_classifier, best_correction = -1., -1, None, None
    started = time.perf_counter()
    epoch = -1
    for epoch in range(max_epochs):
        model.classifier.train()
        correction.train()
        optimizer.zero_grad()
        raw = model.classifier(embeddings)
        corrected = correction(raw, adjacency, data.y, evidence_mask) if use_context else raw
        loss = (
            F.cross_entropy(corrected[masks[0]], data.y[masks[0]])
            + .25 * F.cross_entropy(raw[masks[0]], data.y[masks[0]])
            + 1e-3 * correction.regularization()
        )
        loss.backward()
        optimizer.step()

        model.classifier.eval()
        correction.eval()
        with torch.no_grad():
            raw = model.classifier(embeddings)
            prediction = correction(raw, adjacency, data.y, evidence_mask) if use_context else raw
            validation = accuracy(prediction, data.y, masks[1])
        if validation >= best_value:
            best_value = validation
            best_epoch = epoch
            best_classifier = copy.deepcopy(model.classifier.state_dict())
            best_correction = copy.deepcopy(correction.state_dict())
        if epoch - best_epoch >= patience:
            break
    if best_classifier is None or best_correction is None:
        raise RuntimeError("No valid correction state was produced.")
    model.classifier.load_state_dict(best_classifier)
    correction.load_state_dict(best_correction)
    row_error = (correction.compatibility().sum(dim=1) - 1.).abs().max()
    return correction, {
        "best_epoch": best_epoch + 1,
        "best_val_accuracy": best_value,
        "epochs": epoch + 1,
        "training_seconds": time.perf_counter() - started,
        "strength": float(correction.strength().detach()),
        "compatibility_diagnostics": diagnostics,
        "compatibility_row_sum_max_error": float(row_error.detach()),
    }
