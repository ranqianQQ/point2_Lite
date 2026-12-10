"""Full-batch training and evaluation on fixed node splits."""
import argparse
import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime
from itertools import chain
from statistics import mean, stdev

import torch
from torch.nn import functional as F

from config import CONFIGS, ROOT, Config
from data import Dataset, load_dataset
from models import Hidden27QK


def optimizer_for(model: Hidden27QK, config: Config) -> torch.optim.Adam:
    params = [
        {"params": chain(model.first.parameters(), model.layers.parameters(),
                         model.classifier.parameters())},
        {"params": model.attention.parameters(),
         "lr": config.learning_rate * config.orbit_lr_multiplier},
    ]
    return torch.optim.Adam(params, lr=config.learning_rate, weight_decay=config.weight_decay)


def accuracy(pred: torch.Tensor, labels: torch.Tensor) -> float:
    return (pred == labels).float().mean().item()


def macro_f1(pred: torch.Tensor, labels: torch.Tensor, classes: int) -> float:
    correct = torch.bincount(labels[pred == labels], minlength=classes)
    counts = torch.bincount(pred, minlength=classes) + torch.bincount(labels, minlength=classes)
    return (2 * correct / counts.clamp_min(1)).mean().item()


def train_split(data: Dataset, config: Config, split: int, max_epochs: int) -> dict:
    x, y = data.features, data.labels
    train, val, test = data.masks[split]
    seed = 42 + split
    torch.manual_seed(seed)
    model = Hidden27QK(x.size(1), data.num_classes, config).to(x.device)
    optimizer = optimizer_for(model, config)

    # Start the dropout sequence independently of parameter initialization.
    torch.manual_seed(seed)
    best_val, best_epoch = -1.0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, data.operators)
        loss = F.cross_entropy(logits[train], y[train])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(x, data.operators).argmax(dim=1)
            score = accuracy(pred[val], y[val])
        if score >= best_val:
            best_val, best_epoch, best_pred = score, epoch, pred
        if epoch - best_epoch >= config.patience:
            break

    fingerprint = hashlib.sha256(data.masks[split].cpu().numpy().tobytes()).hexdigest()
    return dict(split=split, seed=seed, split_hash=fingerprint, epochs=epoch,
                best_epoch=best_epoch, best_val_accuracy=best_val,
                test_accuracy=accuracy(best_pred[test], y[test]),
                test_macro_f1=macro_f1(best_pred[test], y[test], data.num_classes))


def run(name: str, device: torch.device, max_epochs: int, config: Config) -> None:
    data = load_dataset(name)
    data = Dataset(data.features.to(device), data.labels.to(device),
                   data.operators.to(device), data.masks.to(device))
    output = ROOT / "exp_results" / name / datetime.now().strftime(f"hop{config.hops}_%Y%m%d_%H%M%S.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    result = dict(dataset=name, config=asdict(config), max_epochs=max_epochs, records=records)
    for split in range(len(data.masks)):
        row = train_split(data, config, split, max_epochs)
        records.append(row)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{name} K={config.hops} [{split + 1}/10]  Acc {row['test_accuracy']:.2%}  "
              f"Macro-F1 {row['test_macro_f1']:.2%}", flush=True)

    for key in ("test_accuracy", "test_macro_f1"):
        scores = [100 * row[key] for row in records]
        print(f"{name} K={config.hops}  {key} (%)  {mean(scores):.2f} ± {stdev(scores):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--hops", type=int, nargs="+", help="Propagation distances per block")
    args = parser.parse_args()
    if args.max_epochs < 1:
        parser.error("--max-epochs must be positive")
    torch.set_num_threads(1)
    if args.hops and min(args.hops) < 1:
        parser.error("--hops must be positive")
    for dataset in args.datasets:
        for k in dict.fromkeys(args.hops or [CONFIGS[dataset].hops]):
            run(dataset, torch.device(args.device), args.max_epochs, replace(CONFIGS[dataset], hops=k))
