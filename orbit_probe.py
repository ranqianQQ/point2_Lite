"""Fixed-split structural probes, plus per-class Orbit SVM and interaction probes."""
import argparse

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from data import load_graph, load_split
from models.orbit_relations import normalize, ppmi, role_similarity
from orbit_baseline import CACHE, OUT, GRAPHS, read, save


def metrics(scores, y, mask, auc=False):
    truth = y[mask]
    scores = scores[mask]
    pred = scores.argmax(1)
    classes = np.arange(scores.shape[1])
    hit = pred == truth
    tp = np.bincount(truth[hit], minlength=len(classes))
    size = np.bincount(truth, minlength=len(classes)) + np.bincount(pred, minlength=len(classes))
    result = dict(accuracy=float(hit.mean()), f1=float(np.mean(2*tp / np.maximum(size, 1))),
                  ce=float(-log_softmax(scores, axis=1)[np.arange(len(truth)), truth].mean()))
    if auc:
        result["auc"] = roc_auc_score(truth[:, None] == classes, scores, average=None).tolist()
    return result


def standard(x, train):
    x = x.astype(np.float32)
    subset = x[train]
    return (x-subset.mean(0)) / np.maximum(subset.std(0), 1e-6)


def frozen(h, extra, y, train, val):
    # Ridge with identical block scaling for all relation types; no test labels.
    blocks = [h] if extra is None else [h, extra]
    x = np.hstack([standard(b, train)/np.sqrt(b.shape[1]) for b in blocks])
    xt = x[train]
    yt = np.eye(y.max()+1, dtype=np.float32)[y[train]]
    prior = yt.mean(0)
    gram = xt.T @ xt
    gram.flat[::len(gram)+1] += 0.01 * len(xt)
    coef = solve(gram, xt.T @ (yt-prior), assume_a="pos", check_finite=False)
    return metrics((x @ coef + prior)*len(prior), y, val)


def probe(name):
    dest, cache = OUT / name, CACHE / name
    graph = load_graph(name)
    y = graph.y.numpy()
    masks = [tuple(m.numpy() for m in load_split(name, i, len(y))) for i in range(10)]
    emb = dict(np.load(cache / "embeddings.npz"))
    path = dest / "standalone.json"
    if not path.exists():
        results = {}
        for key, e in emb.items():
            results[key] = []
            for train, val, test in masks:
                x = standard(e, train)
                model = LogisticRegression(C=1., max_iter=1000, random_state=42).fit(x[train], y[train])
                logits = model.decision_function(x)
                results[key].append(dict(val=metrics(logits, y, val), test=metrics(logits, y, test, True)))
        save(path, results)
        print(name, "standalone complete", flush=True)
    if not all((cache / f"h_{42+i}.npy").exists() for i in range(10)):
        raise FileNotFoundError("Missing frozen representations. Run orbit_baseline.py --prepare-hidden.")
    hidden = [np.load(cache / f"h_{42+i}.npy") for i in range(10)]
    path = dest / "frozen.json"
    scores = read(path) if path.exists() else {}

    def evaluate(label, feature):
        if label not in scores:
            scores[label] = [frozen(hidden[i], feature(i), y, t, v) for i, (t,v,_) in enumerate(masks)]

    evaluate("H", lambda i: None)
    for key in emb:
        evaluate("E:"+key, lambda i: emb[key])
    save(path, scores)
    for key in read(dest / "structure.json"):
        if "S:"+key in scores:
            continue
        o = sp.load_npz(cache / f"{key}.npz")
        m = ppmi(o)
        for kind, matrix in (("raw", normalize(o)), ("P", normalize(m)), ("S", role_similarity(m))):
            if kind == "S":
                sp.save_npz(cache / f"S_{key}.npz", matrix, compressed=False)
            evaluate(kind+":"+key, lambda i: matrix @ hidden[i])
        save(path, scores)
        print(name, "frozen", key, flush=True)
    choices = []
    for i in range(10):
        base = scores["H"][i]["ce"]
        def best(kinds):
            return min((k for k in scores if k.split(":")[0] in kinds and not k.endswith(":0-0")),
                       key=lambda k: scores[k][i]["ce"])
        direct, role = best(("raw", "P")), best(("S",))
        selected = [k for k in (direct, role) if scores[k][i]["ce"] < base]
        choices.append(dict(split=i, direct=direct, role=role, selected=selected,
                            gain={k: base-scores[k][i]["ce"] for k in (direct,role)}))
    save(dest / "selection.json", choices)
    print("PROBED", name, flush=True)


if __name__ == "__main__":
    from orbit_ovr import DATASETS, svm_study
    from orbit_interaction import study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ovr", action="store_true", help="Per-class balanced SVM and frozen fusion study")
    parser.add_argument("--datasets", nargs="+", choices=GRAPHS)
    args = parser.parse_args()
    graphs = args.datasets or (DATASETS if args.ovr else GRAPHS)
    if args.ovr and not set(graphs).issubset(DATASETS):
        parser.error("The OVR study supports only Actor and Chameleon.")
    for graph in graphs:
        if args.ovr:
            svm_study(graph)
            study(graph)
        else:
            probe(graph)
