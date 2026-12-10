"""AutoDL: python -u orbit_positions.py"""
import hashlib
import json
from dataclasses import asdict
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F

from config import CONFIGS, ROOT
from data import Dataset, load_dataset
from models import Hidden27QK
from models.layers import OrbitAttention
from train import accuracy, macro_f1, optimizer_for


# First-layer QK reference, 2026-12-09. Ten-split mean Acc and Macro-F1 (%).
FIRST = {
    "roman-empire": (89.607325, 86.983909),
    "chameleon": (48.539326, 42.222665),
    "squirrel": (44.157304, 36.675020),
}
MODES = ("all_shared", "last", "first_last", "all_independent")
OUT = ROOT / "exp_results" / "orbit_positions"


class PositionStudy(Hidden27QK):
    def __init__(self, in_dim, classes, cfg, mode):
        super().__init__(in_dim, classes, cfg)
        last = cfg.depth - 1
        # self.positions = {"last": (last,), "first_last": (0, last)}.get(mode, range(cfg.depth))
        self.positions = {
            "first": (0,),
            "last": (last,),
            "first_last": (0, last),
        }.get(mode, range(cfg.depth))
        self.independent = mode == "all_independent"
        if self.independent:
            # Keep all attention parameters in the same optimizer group.
            self.attention = nn.ModuleList([self.attention] + [
                OrbitAttention(cfg.hidden_dim, cfg.orbit_dim) for _ in self.layers
            ])

    def forward(self, features, graph):
        hidden = features
        for i, layer in enumerate((self.first, *self.layers)):
            hidden, own = layer(hidden, graph.adjacency)
            if i in self.positions:
                attention = self.attention[i] if self.independent else self.attention
                hidden = attention(own, hidden, graph)
        return self.classifier(hidden)


def fit(data, cfg, mode, split):
    seed = 42 + split
    x, y = data.features, data.labels
    train, val, test = data.masks[split]
    torch.manual_seed(seed)
    model = PositionStudy(x.size(1), data.num_classes, cfg, mode).to(x.device)
    optimizer = optimizer_for(model, cfg)
    torch.manual_seed(seed)
    best, best_epoch = -1.0, 0
    for epoch in range(1, 2001):
        model.train()
        optimizer.zero_grad()
        logits = model(x, data.operators)
        loss = F.cross_entropy(logits[train], y[train])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{mode} split {split} epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(x, data.operators).argmax(1)
            score = accuracy(pred[val], y[val])
        if score >= best:
            best, best_epoch, best_pred = score, epoch, pred
        if epoch - best_epoch >= cfg.patience:
            break

    return dict(split=split, seed=seed, epochs=epoch, best_epoch=best_epoch,
                best_val_accuracy=best, test_accuracy=accuracy(best_pred[test], y[test]),
                test_macro_f1=macro_f1(best_pred[test], y[test], data.num_classes))


def run(name, modes):
    cfg = CONFIGS[name]
    graph = load_dataset(name)
    hashes = [hashlib.sha256(m.numpy().tobytes()).hexdigest() for m in graph.masks]
    data = Dataset(graph.features.cuda(), graph.labels.cuda(),
                   graph.operators.to("cuda:0"), graph.masks.cuda())
    del graph
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        path = folder / f"{mode}.json"
        result = dict(dataset=name, mode=mode, config=asdict(cfg), records=[])
        if path.exists():
            result = json.loads(path.read_text())
            if result["config"] != asdict(cfg) or any(
                r["split_hash"] != hashes[i] for i, r in enumerate(result["records"])
            ):
                raise ValueError(f"Configuration or splits changed: {path}")
        rows = result["records"]
        for i in range(len(rows), 10):
            row = fit(data, cfg, mode, i)
            row["split_hash"] = hashes[i]
            rows.append(row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(path)
            print(f"{name} {mode} [{i+1}/10] Acc {row['test_accuracy']:.2%} "
                  f"F1 {row['test_macro_f1']:.2%}", flush=True)
        metrics = []
        for key, ref in zip(("test_accuracy", "test_macro_f1"), FIRST[name]):
            scores = [100 * r[key] for r in rows]
            metrics.append(f"{key} {mean(scores):.2f} ± {stdev(scores):.2f} "
                           f"({mean(scores)-ref:+.2f} pp vs first)")
        line = f"{name} {mode} | " + " | ".join(metrics)
        print(line, flush=True)
        (folder / f"{mode}.txt").write_text(line + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in FIRST:
        run(name, MODES)
