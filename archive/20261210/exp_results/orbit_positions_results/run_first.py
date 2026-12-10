import hashlib
import json
from dataclasses import asdict
from statistics import mean, stdev

import torch

from config import CONFIGS, ROOT
from data import Dataset, load_dataset
from orbit_positions import fit

NAMES = ("roman-empire", "chameleon", "squirrel")
MODES = ("first", "all_shared", "last", "first_last", "all_independent")
OUT = ROOT / "exp_results" / "orbit_positions"


def run_first(name):
    cfg = CONFIGS[name]
    graph = load_dataset(name)

    hashes = [
        hashlib.sha256(m.numpy().tobytes()).hexdigest()
        for m in graph.masks
    ]

    data = Dataset(
        graph.features.cuda(),
        graph.labels.cuda(),
        graph.operators.to("cuda:0"),
        graph.masks.cuda()
    )
    del graph

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "first.json"

    result = dict(
        dataset=name,
        mode="first",
        config=asdict(cfg),
        records=[]
    )

    if path.exists():
        result = json.loads(path.read_text())

        if result["config"] != asdict(cfg):
            raise ValueError(f"Configuration changed: {path}")

        if result["mode"] != "first":
            raise ValueError(f"Wrong mode: {path}")

    rows = result["records"]

    if len(rows) > 10:
        raise ValueError(f"Too many records: {path}")

    for i, r in enumerate(rows):
        if (
            r["split"] != i
            or r["seed"] != 42 + i
            or r["split_hash"] != hashes[i]
        ):
            raise ValueError(f"Existing first record mismatch: {path}")

    for i in range(len(rows), 10):
        row = fit(data, cfg, "first", i)
        row["split_hash"] = hashes[i]

        rows.append(row)

        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(path)

        print(
            f"{name} first [{i+1}/10] "
            f"Acc {row['test_accuracy']:.2%} "
            f"F1 {row['test_macro_f1']:.2%}",
            flush=True
        )

    print(f"{name} first completed.", flush=True)


def compare():
    for name in NAMES:
        folder = OUT / name

        first = json.loads(
            (folder / "first.json").read_text()
        )["records"]

        if len(first) != 10:
            raise ValueError(f"{name}: first is incomplete")

        first_by_split = {r["split"]: r for r in first}

        for mode in MODES:
            path = folder / f"{mode}.json"

            if not path.exists():
                raise FileNotFoundError(path)

            rows = json.loads(path.read_text())["records"]

            if len(rows) != 10:
                raise ValueError(f"{name} {mode}: incomplete")

            metrics = []

            for key in ("test_accuracy", "test_macro_f1"):
                scores = [100 * r[key] for r in rows]

                msg = (
                    f"{key} {mean(scores):.2f} "
                    f"± {stdev(scores):.2f}"
                )

                if mode != "first":
                    deltas = []

                    for r in rows:
                        ref = first_by_split[r["split"]]

                        if r["split_hash"] != ref["split_hash"]:
                            raise ValueError(
                                f"Split mismatch: {name} {mode}"
                            )

                        deltas.append(
                            100 * (r[key] - ref[key])
                        )

                    msg += (
                        f" ({mean(deltas):+.2f} "
                        f"± {stdev(deltas):.2f} pp vs first)"
                    )

                metrics.append(msg)

            line = f"{name} {mode} | " + " | ".join(metrics)

            print(line, flush=True)

            (folder / f"{mode}.txt").write_text(
                line + "\n",
                encoding="utf-8"
            )


if __name__ == "__main__":
    torch.set_num_threads(1)

    for name in NAMES:
        run_first(name)

    compare()
