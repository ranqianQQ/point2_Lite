"""Check reconstruction sampling on Squirrel and Actor without training."""

import numpy as np

from data import load_graph
from models.reconstruction import UndirectedEdgeReconstruction


MODES = ("uniform", "matched_uniform", "degree_matched")
SEEDS = range(42, 52)
DRAWS_PER_SEED = 3


def undirected_keys(pairs: np.ndarray, node_count: int) -> np.ndarray:
    left, right = pairs
    return np.minimum(left, right) * node_count + np.maximum(left, right)


def audit_dataset(name: str) -> bool:
    data = load_graph(name)
    node_count = data.num_nodes
    edges = data.edge_index.numpy()
    graph_keys = np.unique(undirected_keys(edges[:, edges[0] != edges[1]], node_count))
    ends = np.stack(np.divmod(graph_keys, node_count))
    degree = np.bincount(ends.ravel(), minlength=node_count)

    positive_sets = {}
    passed = True
    print(f"\n{name}: {node_count} nodes, {graph_keys.size} undirected edges")
    for mode in MODES:
        unique_ratios = []
        degree_matches = []
        negative_degree_means = []
        overlaps = loops = samples = 0
        for seed in SEEDS:
            sampler = UndirectedEdgeReconstruction(data.edge_index, node_count, seed, mode)
            positives = sampler.positive_pairs.numpy()
            positive_keys = undirected_keys(positives, node_count)
            expected = positive_sets.setdefault(mode, positive_keys)
            passed &= (
                np.array_equal(positive_keys, expected)
                and np.unique(positive_keys).size == positive_keys.size
                and np.isin(positive_keys, graph_keys).all()
            )
            positive_degrees = np.sort(degree[positives], axis=0)
            for _ in range(DRAWS_PER_SEED):
                negatives = sampler.sample_negative_pairs().numpy()
                if negatives.shape != positives.shape or not (
                    (negatives >= 0) & (negatives < node_count)
                ).all():
                    raise ValueError(f"{name} {mode}: invalid negative pairs")
                keys = undirected_keys(negatives, node_count)
                samples += keys.size
                loops += np.count_nonzero(negatives[0] == negatives[1])
                overlaps += np.count_nonzero(np.isin(keys, graph_keys))
                unique_ratios.append(np.unique(keys).size / keys.size)
                negative_degrees = degree[negatives]
                negative_degree_means.append(negative_degrees.mean())
                matched_degrees = (np.sort(negative_degrees, axis=0) == positive_degrees).all(axis=0)
                degree_matches.append(matched_degrees.mean())
                if mode == "degree_matched":
                    preserves_anchor = (negatives[0] == positives).any(axis=0)
                    passed &= (matched_degrees & preserves_anchor).all()

        coverage = positive_keys.size / graph_keys.size
        passed &= loops == 0 and overlaps == 0
        print(
            f"  {mode}: positives={positive_keys.size}, coverage={coverage:.2%}, "
            f"degree-pair match={np.mean(degree_matches):.2%}, "
            f"negative unique ratio={np.mean(unique_ratios):.2%} "
            f"[{min(unique_ratios):.2%}, {max(unique_ratios):.2%}], "
            f"mean endpoint degree (pos/neg)={positive_degrees.mean():.2f}/"
            f"{np.mean(negative_degree_means):.2f}, "
            f"positive overlap={overlaps}/{samples}, self loops={loops}"
        )

    full_coverage = np.array_equal(positive_sets["uniform"], graph_keys)
    equal = np.array_equal(positive_sets["matched_uniform"], positive_sets["degree_matched"])
    print(f"  Uniform covers all positives: {full_coverage}")
    print(f"  Matched positive sets equal: {equal}")
    return passed and full_coverage and equal


def main() -> None:
    print(f"Seeds {SEEDS.start}-{SEEDS.stop - 1}, {DRAWS_PER_SEED} draws per seed and mode.")
    print("Degree-pair match compares corresponding positive and negative rows.")
    results = [audit_dataset(name) for name in ("squirrel", "actor")]
    if not all(results):
        raise SystemExit("Sampling audit failed.")
    print("\nSampling invariants passed.")


if __name__ == "__main__":
    main()
