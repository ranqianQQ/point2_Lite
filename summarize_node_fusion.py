"""Summarize the four runs listed in the node fusion experiment notes."""

import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent / "exp_results"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def paired_table(folder, with_equal):
    pairs = []
    summaries = []
    for directory in sorted(p for p in folder.iterdir() if p.is_dir()):
        rows = []
        for path in sorted(directory.glob("plainNodefuse_[0-9].json")):
            base = load(path)
            split = base["split"]
            models = {"gate": base, "channel": load(directory / f"plainNodefuse_channel_{split}.json")}
            if with_equal:
                models["equal"] = load(ROOT / "node_fusion_uniform" / directory.name / f"projected_sum_{split}.json")
            row = {k: base[k] for k in ("dataset", "seed", "split", "split_hash")}
            for name, model in models.items():
                assert all(model[k] == base[k] for k in ("dataset", "seed", "split", "split_hash", "config"))
                for stage, metrics in model["results"].items():
                    key = f"{name}_{stage}"
                    row[key] = 100 * metrics["test_accuracy"]
                    row[key + "_val"] = 100 * metrics["best_val_accuracy"]
            rows.append(row)
        pairs.extend(rows)
        scores = {k: mean(r[k] for r in rows) for k in rows[0] if k.startswith(("gate_", "equal_", "channel_"))}
        summaries.append(dict(dataset=directory.name, splits=len(rows), **scores))
    write_table(folder / "paired_results.csv", pairs)
    write_table(folder / "summary.csv", summaries)


def final_table():
    rows = []
    summary = []
    screening = ROOT / "node_fusion"
    confirmation = ROOT / "node_fusion_confirm"
    for directory in sorted(p for p in screening.iterdir() if p.is_dir()):
        dataset_rows = []
        for split in range(10):
            folder = screening if split < 5 else confirmation
            record = load(folder / directory.name / f"plainNodefuse_{split}.json")
            if split == 0:
                config = record["config"]
            assert record["config"] == config and record["seed"] == 42 + split
            scores = {stage: 100 * r["test_accuracy"] for stage, r in record["results"].items()}
            dataset_rows.append(dict(dataset=directory.name, split=split, seed=record["seed"],
                                     split_hash=record["split_hash"], **scores))
        rows.extend(dataset_rows)
        for group, runs in (("0-4", dataset_rows[:5]), ("5-9", dataset_rows[5:]), ("0-9", dataset_rows)):
            gains = [r["corrected"] - r["backbone"] for r in runs]
            summary.append(dict(dataset=directory.name, splits=group,
                                **{k: mean(r[k] for r in runs) for k in scores},
                                gain_pp=mean(gains),
                                vs_refit_pp=mean(r["corrected"] - r["refit"] for r in runs),
                                wins=sum(g>1e-6 for g in gains), ties=sum(abs(g)<=1e-6 for g in gains),
                                losses=sum(g< -1e-6 for g in gains)))
    write_table(confirmation / "paired_results.csv", rows)
    write_table(confirmation / "summary.csv", summary)


if __name__ == "__main__":
    paired_table(ROOT / "node_fusion", with_equal=True)
    paired_table(ROOT / "node_fusion_native", with_equal=False)
    final_table()
