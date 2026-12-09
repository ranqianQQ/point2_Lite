"""Test a common all-orbit fusion rule on frozen validation-selected IGNN features."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from data import load_graph
from orbit_baseline import CACHE, read, save
from orbit_ovr import RESULTS, author_features, fixed_splits, relation_names


def feature_block(x, train):
    z = StandardScaler().fit(x[train]).transform(x).astype(np.float32)
    return z / np.sqrt(np.float32(z.shape[1]))


def within_degree(degree, seed):
    rng = np.random.default_rng(seed)
    perm = np.arange(len(degree))
    for value in np.unique(degree):
        indices = np.flatnonzero(degree == value)
        perm[indices] = rng.permutation(indices)
    return perm


def fit_kernel(k, train, val, test, y):
    """Ridge on H, [H,S] or [H,H tensor S]. Only n by n_train kernels are needed."""
    labels = np.eye(5, dtype=np.float32)[y[train]]
    prior = labels.mean(0)
    gram = np.asfortranarray(k[train])
    gram.flat[::len(train)+1] += .01 * len(train)
    coef = solve(gram, labels-prior, assume_a="pos", overwrite_a=True, check_finite=False)
    logits = k @ coef + prior
    result = {}
    for key, idx in [("val", val), ("test", test)]:
        targets = y[idx]
        pred = logits[idx].argmax(1)
        result[key] = dict(accuracy=float(np.mean(targets == pred)),
                           f1=float(f1_score(targets, pred, average="macro")),
                           auc=roc_auc_score(targets[:, None] == np.arange(5), logits[idx],
                                             average=None).tolist())
    return result


def study(name):
    keys = relation_names(name)
    graph = load_graph(name)
    y = graph.y.numpy()
    masks = fixed_splits(name, graph)
    cache = CACHE / name
    degree = np.diff(sp.load_npz(cache / "0-0.npz").indptr)
    embeddings = author_features(name)
    dest = RESULTS / name / "fusion.json"
    rows = read(dest) if dest.exists() else []
    for i in range(len(rows), len(masks)):
        train, val, test = masks[i]
        h = feature_block(np.load(cache / f"h_{42+i}.npy"), train)
        kh = h @ h[train].T
        s = feature_block(embeddings["all"], train)
        def evaluate(k):
            return fit_kernel(k, train, val, test, y)
        def interaction(z):
            # (H H^T) * (Z Z^T) is the Gram matrix of row-wise tensor products.
            k = z @ z[train].T
            k *= kh
            k += kh
            return evaluate(k)
        row = dict(split=i, H=evaluate(kh), concat=evaluate(kh + s @ s[train].T),
                   interaction=interaction(s))
        perm = within_degree(degree, 10042+i)
        row["shuffle"] = interaction(feature_block(embeddings["all"][perm], train))
        row["single"] = {key: interaction(feature_block(embeddings[key], train)) for key in keys}
        rows.append(row)
        save(dest, rows)
        print(name, "fusion", i, flush=True)
    print(name, "complete", {k: round(np.mean([r[k]["test"]["accuracy"] for r in rows])*100, 3)
                             for k in ("H","concat","interaction","shuffle")}, flush=True)
