"""Backbone-only validation selection on WebKB, plus the local Cora reference protocol."""

import argparse
import json
import time
from dataclasses import replace
from statistics import mean
from run import BASE, OUT, SUFFIX, save
import torch
from config import MODEL_SETTINGS
from data import load_graph, load_split, _toy_split
from models.orbit import FourCycleCounts
from train_backbone import build_variant, fit
from utils import split_fingerprint, seed_everything

HISTORY = OUT/"cora_reference.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(name, device):
    is_cora = name == "cora"
    main = OUT/name
    dest = main/"baseline_check"
    dest.mkdir(exist_ok=True,parents=True)
    data = load_graph(name)
    masks = [(_toy_split(data.num_nodes,i) if is_cora else load_split(name,i,data.num_nodes)) for i in range(10)]
    hashes = [split_fingerprint(m) for m in masks]
    historical = None
    if is_cora:
        history = read(HISTORY)
        assert hashes == history["split_hashes"]
        historical = mean(r["test_accuracy"] for r in history["records"])
    counts = FourCycleCounts.from_edges(data.edge_index,data.num_nodes)
    data = data.to(device)
    masks = [tuple(mask.to(device) for mask in split) for split in masks]
    reference = replace(MODEL_SETTINGS[name], hidden_channels=32,learning_rate=.01,spectral_learning_rate=.01,
                        patience=100,normalization="none",input_dropout=.41,hidden_dropout=.41,classifier_dropout=.41)

    def group(mode,limit,phase):
        path = dest/f"{phase}_{mode}.json"
        rows = read(path) if path.exists() else []
        for i in range(len(rows),3 if phase=="validation" else 10):
            seed=42+i
            seed_everything(seed)
            model=build_variant(name,data,device,BASE+SUFFIX[mode],config=reference,orbit_counts=counts,seed=seed,c4_limit=limit)
            row=fit(model,data,masks[i],seed,3000 if is_cora else 2000,final_test_only=True,evaluate_test=phase=="final")
            row.update(dataset=name,split=i,seed=seed,split_hash=hashes[i],config=str(reference),limit=limit,mode=mode)
            rows.append(row)
            save(path,rows)
        return rows

    if is_cora:
        limit=.2
        use_reference=True
        votes={}
    else:
        challenger=group("base",.2,"validation")
        # Main study runs independently. The first three baseline validation scores
        # alone suffice for selection. Test metrics do not enter this choice.
        base_file=main/"final_base_0.2_0.json"
        while not base_file.exists() or len(read(base_file))<3:
            time.sleep(4)
        incumbent=read(base_file)[:3]
        assert [r["split_hash"] for r in incumbent] == hashes[:3]
        sizes=[int(m[1].sum()) for m in masks[:3]]
        def val(rows):
            return mean(round(r["best_val_accuracy"]*n)/n for r,n in zip(rows,sizes))
        votes={"shared64":val(incumbent),"reference32":val(challenger)}
        use_reference=votes["reference32"]>votes["shared64"]
        limit=read(main/"selection.json")["selected"]
    save(dest/"choice.json",dict(selected="reference32" if use_reference else "shared64",val=votes,
                                 historical_plain_seed42=historical,limit=limit,hashes=hashes,device=device))
    if use_reference:
        for mode in ("base","orbit","shuffle","count"):
            group(mode,limit,"final")
    print("DONE",name,votes,use_reference,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",nargs="+",choices=("cornell","texas","wisconsin","cora"))
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(1)
    for name in args.datasets:
        check(name,args.device)
