"""Compare new arms to archived tests on exactly the same nodes and configuration."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    results = []
    for p in sorted(root.glob("*/*.json")):
        row = read(p)
        dataset, split, arm = row["dataset"], row["split"], row["arm"]
        folder = "node_fusion" if split < 5 else "node_fusion_confirm"
        base = read(root.parent / folder / dataset / f"plainNodefuse_{split}.json")
        assert all(base[k] == row[k] for k in ("split_hash", "seed", "dataset", "split", "config"))
        gate = base["results"]["backbone"]
        comparisons = [(arm, row["metrics"], "gate", gate)]
        if arm == "ncif_followup":
            for key, control, reference in (("corrected", "ncif_refit", row["metrics"]["refit"]),
                                            ("corrected", "ncif", row["metrics"]),
                                            ("corrected", "gate", gate),
                                            ("corrected", "gate_gcc", base["results"]["corrected"])):
                comparisons.append(("ncif_gcc", row["metrics"][key], control, reference))
        if arm == "corrections":
            comparisons = []
            matrix = row["metrics"]["matrix_ablations"]
            for name, m in matrix.items():
                comparisons.append(("gcc_" + name, m, "refit", base["results"]["refit"]))
                comparisons.append(("gcc_" + name, m, "gate", gate))
            for name in ("identity", "fixed", "unseeded"):
                comparisons.append(("gcc_learned", matrix["learned"], "gcc_" + name, matrix[name]))
            comparisons.append(("repeated_gate", row["metrics"], "gate", gate))
        if arm == "channel_identity" and split < 5:
            channel = read(root.parent / folder / dataset / f"plainNodefuse_channel_{split}.json")
            assert channel["split_hash"] == row["split_hash"] and channel["config"] == row["config"]
            comparisons.append(("channel_learned", channel["results"]["backbone"], arm, row["metrics"]))
        for name, m, control, reference in comparisons:
            results.append(dict(dataset=dataset, split=split, seed=row["seed"], split_hash=row["split_hash"],
                                arm=name, control=control, test=100*m["test_accuracy"],
                                baseline=100*reference["test_accuracy"],
                                test_gain=100*(m["test_accuracy"] - reference["test_accuracy"]),
                                val_gain=100*(m["best_val_accuracy"] - reference["best_val_accuracy"])))
    groups = defaultdict(list)
    for row in results:
        groups[row["arm"], row["control"], row["dataset"]].append(row)
    summary = []
    for (arm, control, dataset), group in sorted(groups.items()):
        diffs = [r["test_gain"] for r in group]
        summary.append(dict(arm=arm, control=control, dataset=dataset, splits=len(group),
                            test=mean(r["test"] for r in group), baseline=mean(r["baseline"] for r in group),
                            test_gain=mean(diffs), val_gain=mean(r["val_gain"] for r in group),
                            wins=sum(d > 1e-6 for d in diffs), ties=sum(abs(d)<=1e-6 for d in diffs),
                            losses=sum(d < -1e-6 for d in diffs)))
    save(root / "paired.csv", results)
    save(root / "summary.csv", summary)
    by_arm = defaultdict(list)
    for r in summary:
        by_arm[r["arm"], r["control"]].append(r)
    macro = []
    for (arm, control), group in by_arm.items():
        macro.append(dict(arm=arm, control=control, datasets=len(group),
                          min_splits=min(r["splits"] for r in group),
                          max_splits=max(r["splits"] for r in group),
                          val_gain=mean(r["val_gain"] for r in group),
                          test_gain=mean(r["test_gain"] for r in group),
                          positive_graphs=sum(r["test_gain"]>1e-6 for r in group)))
    save(root / "macro.csv", sorted(macro, key=lambda r: -r["val_gain"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("exp_results/module_screen"))
    summarize(parser.parse_args().folder)
