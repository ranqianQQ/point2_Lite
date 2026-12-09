"""Cache exact orbit counts, structural controls and label-free embeddings."""
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.utils.extmath import randomized_svd

from data import load_graph
from models.orbit_relations import simple_graph, ppmi, relations
from orbit_baseline import CACHE, OUT, GRAPHS, save


def degree_profile(a, w):
    """Compact StrucGCN-inspired control: degree quantiles on exact shells 1, 2."""
    degree = np.diff(a.indptr)
    cols = [np.log1p(degree)[:, None]]
    for matrix in (a, w):
        rows = np.zeros((len(degree), 10))
        for i, (lo, hi) in enumerate(zip(matrix.indptr, matrix.indptr[1:])):
            if hi > lo:
                rows[i, 0] = hi-lo
                rows[i, 1:] = np.quantile(degree[matrix.indices[lo:hi]], np.linspace(0, 1, 9))
        cols.append(np.log1p(rows))
    return np.hstack(cols)


def prepare(name):
    dest = CACHE / name
    dest.mkdir(parents=True, exist_ok=True)
    data = load_graph(name)
    a = simple_graph(data)
    stats, embeddings, gdv = {}, {}, {}
    start = perf_counter()
    for r, o in relations(a):
        o.eliminate_zeros()
        o.sort_indices()
        mass = o.sum(1).A1
        # One row records the orbit once per matching column role in an instance.
        multiplicity = {"2-1":2, "3-3":2, "7-6":3, "8-8":2, "11-10":2,
                        "12-13":2, "13-12":2, "14-14":3, "6--6":2, "9--10":2}
        role = int(r.split("-")[0])
        count = mass // multiplicity.get(r, 1)
        if role in gdv and not np.array_equal(count, gdv[role]):
            raise ValueError(f"Inconsistent row counts for orbit {r}")
        gdv[role] = count
        sp.save_npz(dest / f"{r}.npz", o, compressed=False)
        m = ppmi(o)
        u, s, _ = randomized_svd(m, n_components=data.num_classes, n_iter=7, random_state=42)
        embeddings[r] = u*s
        stats[r] = dict(nnz=o.nnz, density=o.nnz/a.shape[0]**2, total=int(mass.sum()),
                        coverage=float((mass>0).mean()), ppmi_nnz=m.nnz,
                        degree_rho=float(spearmanr(gdv[0], mass)[0]) if np.ptp(mass) else None,
                        elapsed_s=round(perf_counter()-start, 3))
        print(name, r, o.nnz, stats[r]["elapsed_s"], flush=True)
        if r == "1--1":
            embeddings["shells"] = degree_profile(a, o)
    if len(stats) != 28 or len(gdv) != 15:
        raise ValueError("Incomplete orbit enumeration")
    embeddings["degree"] = np.log1p(gdv[0])[:, None]
    embeddings["gdv"] = np.log1p(np.stack([gdv[i] for i in range(15)], axis=1))
    embeddings["all"] = np.hstack([embeddings[r] for r in stats])
    u, s, _ = randomized_svd(ppmi(a @ a), n_components=data.num_classes, n_iter=7, random_state=42)
    embeddings["A2"] = u*s
    np.savez(dest / "embeddings.npz", **embeddings)
    save(OUT / name / "structure.json", stats)


if __name__ == "__main__":
    for graph in GRAPHS:
        prepare(graph)
