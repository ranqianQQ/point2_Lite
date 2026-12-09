"""AutoDL: python -u orbit_hidden_tune.py [--shuffle-only].

Ten fixed splits. Search one shared setting by mean validation accuracy.
Every baseline, tuning candidate, and control is retrained on each invocation.
No historical JSON/NPY experiment records are loaded.
Shuffle and uniform attention are controls, never tuning candidates.
"""
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from io import StringIO
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from config import MODEL_SETTINGS
from data import load_graph, load_split
from models import GraphFusionModel
from models.orbit_operator import OrbitOperator, prepare_operator_inputs
from orbit_baseline import BASE, ROOT, save
from train_backbone import TOPOLOGY_CACHE, fit
from utils import accuracy, macro_f1, seed_everything, split_fingerprint

RESULTS = ROOT / "exp_results"
DEFAULT_GRAPHS = ("roman-empire", "chameleon", "squirrel")
GRAPHS = DEFAULT_GRAPHS + ("actor", "amazon-ratings")


@dataclass(frozen=True)
class Setting:
    width: int = 32
    lr_mult: float = 1.0
    scale: float = 1.0
    control: str = "node"

    @property
    def key(self):
        return f"{self.control}_w{self.width}_lr{self.lr_mult:g}_s{self.scale:g}"


DEFAULT = Setting()


class Trial(GraphFusionModel):
    def __init__(self, data, bank, setting):
        cfg = MODEL_SETTINGS[data.name]
        super().__init__(data.num_features, data.num_classes, cfg, spectral=False,
                         fusion_mode=BASE, cache_name=data.name)
        self.lr_mult = setting.lr_mult
        mode = "Mean" if setting.control == "uniform" else "Hidden27"
        self.orbit_operator = OrbitOperator(bank, self.blocks[0].out_channels, mode,
                                            width=setting.width, input_dim=cfg.hidden_channels)
        # Scale the output before gating so diagnostics measure the actual change.
        if setting.scale != 1:
            self.orbit_operator.output.register_forward_hook(
                lambda module, inputs, output: output * setting.scale)

    def make_optimizer(self):
        if self.lr_mult == 1:
            return super().make_optimizer()
        main = [p for k, p in self.named_parameters() if not k.startswith("orbit_operator.")]
        lr = self.config.learning_rate
        return torch.optim.Adam([{"params": main, "lr": lr},
                                 {"params": self.orbit_operator.parameters(), "lr": lr*self.lr_mult}],
                                lr=lr, weight_decay=self.config.weight_decay)




class Study:
    def __init__(self, name, args):
        self.name = name
        self.root = args.output / "runs" / name
        self.device = torch.device(args.device)
        self.graph = load_graph(name)
        self.masks = [load_split(name, i, self.graph.num_nodes) for i in range(10)]
        self.hashes = [split_fingerprint(m) for m in self.masks]
        # All runs are fresh on every invocation. These dictionaries only cache
        # results produced during the current Python process.
        self.base = {}
        self.cache = {}

    def run_baseline(self):
        """Train the plain baseline on all ten fixed splits for this invocation."""
        data = self.graph.clone().to(self.device)
        folder = self.root / "baseline"

        for i in range(10):
            if i in self.base:
                continue

            seed = 42 + i
            seed_everything(seed)
            model = GraphFusionModel(
                data.num_features,
                data.num_classes,
                MODEL_SETTINGS[self.name],
                spectral=False,
                fusion_mode=BASE,
                cache_name=self.name,
            ).to(self.device)
            masks = tuple(t.to(self.device) for t in self.masks[i])

            with redirect_stdout(StringIO()):
                row = fit(model, data, masks, seed, 2000, evaluate_test=False)

            # fit restores the validation-selected checkpoint. Test metrics are
            # calculated later from saved predictions, never used for selection.
            model.eval()
            with torch.no_grad():
                pred = model.logits(data.edge_index, data.x).argmax(1).cpu().numpy()

            row.update(dict(
                dataset=self.name,
                split=i,
                seed=seed,
                split_hash=self.hashes[i],
                config=str(MODEL_SETTINGS[self.name]),
                max_epochs=2000,
                mode="base",
            ))

            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f"{i}.tmp.npy"
            np.save(tmp, pred.astype(np.int32))
            tmp.replace(folder / f"{i}.npy")
            save(folder / f"{i}.json", row)
            self.base[i] = row

            print(
                self.name,
                "Baseline",
                f"{i+1}/10 val={row['best_val_accuracy']:.3%}",
                f"epochs={row['epochs']}",
                flush=True,
            )
            del model

    def records(self, setting):
        # In-memory cache only. Existing JSON/NPY files are never loaded.
        return self.cache.setdefault(setting, {})

    def metadata(self, setting, i):
        return dict(dataset=self.name, split=i, seed=42+i, split_hash=self.hashes[i],
                    config=str(MODEL_SETTINGS[self.name]), setting=asdict(setting),
                    max_epochs=2000, shuffle_seed=10042+i if setting.control == "shuffle" else None)

    def run(self, settings):
        data = bank = None
        for setting in dict.fromkeys(settings):
            rows = self.records(setting)
            folder = self.root / setting.key
            print(self.name, setting.key, f"current-run cache {len(rows)}/10", flush=True)
            for i in range(10):
                if i in rows:
                    continue
                if data is None:
                    data = self.graph.clone().to(self.device)
                shuffle = setting.control == "shuffle"
                mode = "HiddenShuffle27" if shuffle else "Hidden27"
                seed = 42+i
                if bank is None or shuffle:
                    bank = prepare_operator_inputs(self.graph, TOPOLOGY_CACHE, mode, seed)
                    if torch.is_tensor(bank.values):
                        bank.values = bank.values.to(data.x.dtype)
                    bank = bank.to(self.device)
                seed_everything(seed)
                model = Trial(data, bank, setting).to(self.device)
                masks = tuple(t.to(self.device) for t in self.masks[i])
                with redirect_stdout(StringIO()):
                    row = fit(model, data, masks, seed, 2000, evaluate_test=False)
                # fit restores the validation-selected checkpoint. Save predictions only,
                # so the winner can be evaluated without retraining or scoring other trials.
                model.eval()
                with torch.no_grad():
                    pred = model.logits(data.edge_index, data.x).argmax(1).cpu().numpy()
                row.update(self.metadata(setting, i))
                folder.mkdir(parents=True, exist_ok=True)
                tmp = folder / f"{i}.tmp.npy"
                np.save(tmp, pred.astype(np.int32))
                tmp.replace(folder / f"{i}.npy")
                save(folder / f"{i}.json", row)
                rows[i] = row
                print(self.name, setting.key, f"{i+1}/10 val={row['best_val_accuracy']:.3%}",
                      f"epochs={row['epochs']}", flush=True)
                del model
                if shuffle:
                    bank = None

    def scores(self, setting):
        rows = self.base if setting is None else self.records(setting)
        if len(rows) != 10:
            return []

        result = []
        for i in range(10):
            r = rows[i]
            if "test_accuracy" in r and "test_macro_f1" in r:
                acc, f1 = r["test_accuracy"], r["test_macro_f1"]
            else:
                run_name = "baseline" if setting is None else setting.key
                pred_path = self.root / run_name / f"{i}.npy"
                if not pred_path.exists():
                    raise FileNotFoundError(
                        f"Missing predictions for the current run: {pred_path}"
                    )
                pred = np.load(pred_path, allow_pickle=False)
                logits = torch.nn.functional.one_hot(
                    torch.from_numpy(pred).long(), self.graph.num_classes
                )
                y, test = self.graph.y, self.masks[i][2]
                acc, f1 = accuracy(logits, y, test), macro_f1(logits, y, test)

            result.append(dict(
                split=i,
                seed=42+i,
                split_hash=self.hashes[i],
                test_accuracy=acc,
                test_macro_f1=f1,
                ratio=r.get("orbit_operator", {}).get("correction_norm_ratio", 0.0),
            ))
        return result

def search(studies, args, folder):
    incumbent = DEFAULT
    history = []
    for field, values in (("width", args.widths), ("lr_mult", args.lr_mults), ("scale", args.scales)):
        # Include the incumbent first so exact ties keep the simpler existing choice.
        grid = list(dict.fromkeys([incumbent] + [replace(incumbent, **{field: v}) for v in values]))
        for study in studies:
            study.run(grid)
        scores = {}
        for s in grid:
            per_graph = {g.name: mean(r["best_val_accuracy"] for r in g.records(s).values())
                         for g in studies}
            scores[s] = mean(per_graph.values())
            history.append(dict(stage=field, setting=asdict(s), val=per_graph, mean_val=scores[s]))
            print(field, s.key, f"mean val={scores[s]:.4%}", flush=True)
        incumbent = max(grid, key=scores.get)
        print("Selected", incumbent.key, flush=True)
    save(folder / "selection.json", dict(datasets=[g.name for g in studies],
                                          selected=asdict(incumbent), trials=history))
    return incumbent


def pm(rows, key):
    values = [100*r[key] for r in rows]
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def report(studies, winner, folder, only_shuffle):
    results = {}
    lines = [f"# Hidden27 · {winner.key}", "",
             "Ten validation-selected splits. Mean ± sample SD (%). Deltas in percentage points.",
             "", "|Dataset|Run|Accuracy|Macro-F1|Residual ratio %|",
             "|---|---|---:|---:|---:|"]
    paired = ["", "|Dataset|Hidden27 minus|ΔAcc|W/T/L|ΔF1|W/T/L|", "|---|---|---:|---:|---:|---:|"]
    for study in studies:
        groups = {"Baseline": None, "Hidden27": winner,
                  "Shuffle": replace(winner, control="shuffle")}
        if not only_shuffle:
            groups["Uniform"] = replace(winner, control="uniform")
            if winner != DEFAULT:
                groups["Default32"] = DEFAULT
        runs = results[study.name] = {}
        for label, setting in groups.items():
            rows = study.scores(setting)
            if not rows:
                print(study.name, label, "no complete reference", flush=True)
                continue
            runs[label] = rows
            ratio = "—" if setting is None else f"{100*mean(r['ratio'] for r in rows):.2f}"
            lines.append(f"|{study.name}|{label}|{pm(rows,'test_accuracy')}|{pm(rows,'test_macro_f1')}|{ratio}|")
        if "Hidden27" in runs:
            for label, rows in runs.items():
                if label == "Hidden27":
                    continue
                cells = []
                for k in ("test_accuracy", "test_macro_f1"):
                    delta = [100*(r[k]-b[k]) for r,b in zip(runs["Hidden27"], rows)]
                    cells += [f"{mean(delta):+.2f}", "/".join(str(sum(fn(x) for x in delta)) for fn in
                              (lambda x: x>0, lambda x: x==0, lambda x: x<0))]
                paired.append(f"|{study.name}|{label}|" + "|".join(cells) + "|")
    save(folder / "scores.json", dict(setting=asdict(winner), results=results))
    summary = "\n".join(lines + paired) + "\n"
    (folder / "summary.md").write_text(summary, encoding="utf8")
    print(summary, folder, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", choices=GRAPHS, nargs="+", default=DEFAULT_GRAPHS)
    p.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--lr-mults", type=float, nargs="+", default=[0.25, 0.5, 1., 2.])
    p.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 1.])
    p.add_argument("--shuffle-only", action="store_true", help="Only Roman-Empire, default width 32")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, default=RESULTS / "orbit_hidden27_tune_fresh")
    args = p.parse_args()
    if any(not isfinite(x) or x <= 0 for x in args.widths + args.lr_mults + args.scales):
        p.error("All search values must be positive and finite.")
    torch.set_num_threads(1)
    names = ["roman-empire"] if args.shuffle_only else list(dict.fromkeys(args.datasets))
    studies = [Study(n, args) for n in names]

    # Fully fresh run: retrain the baseline too, so no historical experiment
    # records are required for the final comparison report.
    for study in studies:
        study.run_baseline()

    roman = next((g for g in studies if g.name == "roman-empire"), None)
    if roman:
        roman.run([replace(DEFAULT, control="shuffle")])
    if args.shuffle_only:
        report([roman], DEFAULT, args.output / "roman_shuffle", True)
        return
    folder = args.output / ("_".join(names))
    winner = search(studies, args, folder)
    if roman:
        report([roman], DEFAULT, args.output / "roman_shuffle", True)
    # No control scores can participate in selecting the shared setting.
    for g in studies:
        g.run([replace(winner, control="uniform"), replace(winner, control="shuffle")])
    report(studies, winner, folder, False)


if __name__ == "__main__":
    main()
