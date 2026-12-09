"""Per-class orbit SVM study on the two local graphs.

Reference implementation: github.com/samwindels/gradco_analysis, scripts
orbit_ppmi.py, compute_svd.py and train_ovr_per_class.py. Use sparse inputs,
fix the randomized SVD seed and retain only the coordinates used by the SVM.
"""
import hashlib
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from data import load_graph, load_split
from models.orbit_relations import ppmi
from orbit_baseline import CACHE, OUT, ROOT, load_baseline, read, save
from utils import split_fingerprint

DATASETS = ("actor", "chameleon")
RESULTS = ROOT / "exp_results" / "orbit_ovr_20261207"
SEED = 42


def relation_names(name):
    if name not in DATASETS:
        raise ValueError(name)
    keys = list(read(OUT / name / "structure.json"))
    if len(keys) != 28:
        raise ValueError("Expected all 28 orbit adjacencies")
    return keys


def author_features(name):
    cache = CACHE / name
    dest = cache / "ovr_identity_svd42"
    dest.mkdir(exist_ok=True)
    features = {}
    for i, key in enumerate(relation_names(name)):
        path = dest / (key + ".npy")
        if not path.exists():
            o = sp.load_npz(cache / (key + ".npz"))
            n = o.shape[0]
            m = ppmi(o.astype(np.float32) + sp.eye(n, format="csr", dtype=np.float64))
            rank = min(500, round(n/2))
            svd = TruncatedSVD(n_components=rank, n_iter=5, random_state=SEED)
            z = svd.fit_transform(m)[:, :5].copy()
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, z)
            tmp.replace(path)
            print(name, "OPMI+I", i+1, key, flush=True)
        features[key] = np.load(path)
    features["all"] = np.hstack(list(features.values()))
    return features


def fixed_splits(name, graph):
    refs = load_baseline(name)
    masks = [load_split(name, i, graph.num_nodes) for i in range(10)]
    if any(split_fingerprint(m) != ref["split_hash"] for m, ref in zip(masks, refs)):
        raise ValueError("Reference split mismatch")
    return [tuple(np.flatnonzero(m.numpy()) for m in split) for split in masks]


def paper_splits(binary):
    cv = StratifiedShuffleSplit(n_splits=10, test_size=.2, random_state=SEED)
    return [(train, None, test) for train, test in cv.split(np.zeros(len(binary)), binary)]


def fingerprint(train, val, test):
    return hashlib.sha256(b"".join(np.asarray(x, dtype="<i8").tobytes()
                                   for x in (train, val, test) if x is not None)).hexdigest()


def evaluate_svm(features, y, fixed=None):
    """Binary one-vs-rest AUC. Use primal LinearSVC for n_samples > n_features."""
    result = {}
    for cls in range(5):
        target = (y == cls).astype(np.int32)
        splits = paper_splits(target) if fixed is None else fixed
        result[str(cls)] = {"positives": int(target.sum()),
                            "splits": [fingerprint(*s) for s in splits], "scores": {}}
        scores = result[str(cls)]["scores"]
        for key, emb in features.items():
            x = emb.astype(np.float64)
            if fixed is None:
                x = StandardScaler().fit_transform(x)
            test_auc, val_auc = [], []
            for train, val, test in splits:
                z = x if fixed is None else StandardScaler().fit(x[train]).transform(x)
                svm = LinearSVC(C=1, class_weight="balanced", max_iter=1000,
                                dual=False, random_state=SEED)
                svm.fit(z[train], target[train])
                if svm.n_iter_ >= svm.max_iter:
                    raise RuntimeError(f"Check SVM convergence for {key} / {cls}")
                pred = svm.decision_function(z)
                test_auc.append(float(roc_auc_score(target[test], pred[test])))
                if val is not None:
                    val_auc.append(float(roc_auc_score(target[val], pred[val])))
            scores[key] = dict(test=test_auc, mean=float(np.mean(test_auc)),
                               std=float(np.std(test_auc, ddof=1)))
            if val_auc:
                scores[key]["val"] = val_auc
        ranking = sorted((k for k in scores if k != "all"), key=lambda k: -scores[k]["mean"])
        result[str(cls)]["ranking"] = ranking
        if fixed is not None:
            # No test ranking or mean across overlapping splits enters this choice.
            selected = [max((k for k in features if k != "all"), key=lambda k: scores[k]["val"][i])
                        for i in range(10)]
            result[str(cls)]["validation_choice"] = dict(
                keys=selected, counts=dict(Counter(selected)),
                test=[scores[k]["test"][i] for i, k in enumerate(selected)])
    return result


def svm_study(name):
    graph = load_graph(name)
    y = graph.y.numpy()
    masks = fixed_splits(name, graph)
    dest = RESULTS / name
    with np.load(CACHE / name / "embeddings.npz") as archive:
        old = {k: archive[k] for k in relation_names(name) + ["all"]}
    features = author_features(name)
    for kind, source, split in (("paper80", features, None), ("fixed", features, masks),
                                ("fixed_original", old, masks)):
        path = dest / (kind + ".json")
        if not path.exists():
            save(path, evaluate_svm(source, y, split))
        print(name, kind, [(v["ranking"][0], round(v["scores"][v["ranking"][0]]["mean"],4),
                            round(v["scores"]["all"]["mean"],4)) for v in read(path).values()], flush=True)
