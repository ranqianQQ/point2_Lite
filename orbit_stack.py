"""Common class-score stacking for Actor and Chameleon. No per-graph orbit selection."""
import argparse
import contextlib
import io

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from scipy.optimize import minimize
from torch import nn

from data import load_graph, load_split
from orbit_baseline import BASE, CACHE, read, save, load_baseline
from orbit_ovr import DATASETS, RESULTS, author_features, fixed_splits
from train_backbone import build_variant, fit
from utils import accuracy, macro_f1, seed_everything


def binary_margin(z, target, idx):
    """Solve the same L2 squared-hinge objective if LIBLINEAR hits its cap."""
    clf = LinearSVC(C=1, class_weight="balanced", dual=False, max_iter=1000, random_state=42)
    clf.fit(z[idx], target)
    if clf.n_iter_ < clf.max_iter:
        return clf.decision_function(z)
    xb = np.column_stack((z[idx], np.ones(len(idx))))
    sign = 2. * target - 1.
    weights = len(idx) / (2 * np.bincount(target.astype(int))[target.astype(int)])

    def objective(w):
        slack = np.maximum(0, 1. - sign * (xb @ w))
        return (.5 * (w @ w) + weights @ (slack**2),
                w - 2. * (xb.T @ (weights * sign * slack)))

    solution = minimize(objective, np.r_[clf.coef_[0], clf.intercept_], jac=True,
                        method="L-BFGS-B", options={"maxiter": 10000, "ftol": 1e-12})
    if not solution.success:
        raise RuntimeError(solution.message)
    print("Converged with squared-hinge fallback", solution.nit, flush=True)
    return z @ solution.x[:-1] + solution.x[-1]


def class_scores(x, y, train, seed):
    """OOF margins on training nodes; average the same five models on unseen nodes."""
    scores = np.zeros((len(y), 5), dtype=np.float64)
    other = np.setdiff1d(np.arange(len(y)), train)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for a, b in folds.split(train, y[train]):
        fit_idx, hold = train[a], train[b]
        z = StandardScaler().fit(x[fit_idx]).transform(x)
        for c in range(5):
            margin = binary_margin(z, y[fit_idx] == c, fit_idx)
            scores[hold, c] = margin[hold]
            scores[other, c] += margin[other] / 5
    return StandardScaler().fit(scores[train]).transform(scores).astype(np.float32)


class ScoreHead(nn.Module):
    def __init__(self, head, scores):
        super().__init__()
        self.head = head
        self.register_buffer("scores", scores, persistent=False)
        self.weight = nn.Parameter(scores.new_zeros((5, 5)))

    def forward(self, h):
        return self.head(h) + self.scores @ self.weight


def run(name):
    graph = load_graph(name)
    refs = load_baseline(name)
    splits = fixed_splits(name, graph)
    dest = RESULTS / name / "stack.json"
    rows = read(dest) if dest.exists() else []
    x = author_features(name)["all"].astype(np.float64)
    y = graph.y.numpy()
    data = graph.to("cuda:0")
    for i in range(len(rows), 10):
        seed = refs[i]["seed"]
        cache = CACHE / name / "ovr_identity_svd42" / f"oof5_{seed}.npy"
        if not cache.exists():
            scores = class_scores(x, y, splits[i][0], seed)
            np.save(cache, scores)
        scores = torch.from_numpy(np.load(cache)).to(data.x.device)
        masks = tuple(m.to(data.x.device) for m in load_split(name, i, len(y)))
        seed_everything(seed)
        model = build_variant(name, data, data.x.device, BASE)
        model.classifier = ScoreHead(model.classifier, scores)
        with contextlib.redirect_stdout(io.StringIO()):
            row = fit(model, data, masks, seed, 2000, final_test_only=True)
        with torch.no_grad():
            hidden = model(data.edge_index, data.x)
            plain = model.classifier.head(hidden)
            extra = scores @ model.classifier.weight
            row.update(dataset=name, variant=BASE+"_OrbitStack", split=i, seed=seed,
                       config=str(model.config), split_hash=refs[i]["split_hash"],
                       weights=model.classifier.weight.tolist(),
                       no_score_accuracy=accuracy(plain, data.y, masks[2]),
                       no_score_f1=macro_f1(plain, data.y, masks[2]),
                       score_flip_rate=(plain.argmax(1) != (plain+extra).argmax(1))[masks[2]].float().mean().item())
        rows.append(row)
        save(dest, rows)
        print(name, "stack", i, row["epochs"], round(row["training_seconds"],1), flush=True)
    print(name, "STACK COMPLETE", [round(100*np.mean([r[k] for r in rows]), 3)
                                  for k in ("test_accuracy","test_macro_f1","no_score_accuracy","score_flip_rate")],
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    torch.set_num_threads(1)
    for dataset in parser.parse_args().datasets:
        run(dataset)
