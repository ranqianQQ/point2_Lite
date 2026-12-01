"""Swap DHGR and Strut with raw adjacency on their original nodes and splits."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to gvae-main/point2 containing train.py and results.json")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("exp_results/archived_matrices"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.archive.resolve()))
    import train as original

    saved = json.loads((args.archive / "results.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**saved["settings"])
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    for name in ("chameleon", "actor"):
        data, _ = original.load_data(name, Path(cfg.data_root), Path(cfg.actor_cache))
        x, y = data.x.float(), data.y.view(-1).long()
        classes = int(y.max()) + 1
        edges, w = original.clean_matrix(data.edge_index, torch.ones(data.edge_index.size(1)), len(y), "mean")
        raw = original.propagation_matrix(edges, w, len(y), device)
        strut_edges, w = original.load_strut(Path(cfg.structures) / "output" / name, len(y))
        strut = original.propagation_matrix(strut_edges, w, len(y), device)
        for split in range(args.splits):
            dhgr_path = Path(cfg.structures) / "DHGR_Struct" / original.DATASETS[name].format(split=split)
            dhgr_edges, w = original.load_dhgr(dhgr_path, data, split)
            dhgr = original.propagation_matrix(dhgr_edges, w, len(y), device)
            masks = tuple(data[key][:, split].bool() for key in original.MASKS)
            valid, context = original.label_context(dhgr_edges, w, y, masks[0], classes)
            for arm, left, right in (("raw_raw", raw, raw), ("dhgr_raw", dhgr, raw),
                                     ("raw_strut", raw, strut), ("dhgr_strut", dhgr, strut)):
                path = args.output / name / f"{arm}_{split}.json"
                if path.exists():
                    continue
                values = (x, y, masks, left, right, valid, context, classes)
                r = original.train_variant(cfg, "cls", name, split, values, strut_edges)
                r.update(arm=arm, device=str(device), split_hash=hashlib.sha256(torch.stack(masks).numpy().tobytes()).hexdigest())
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(r, indent=2), encoding="utf-8")
                print(name, split, arm, r["test_accuracy"], flush=True)


if __name__ == "__main__":
    main()
