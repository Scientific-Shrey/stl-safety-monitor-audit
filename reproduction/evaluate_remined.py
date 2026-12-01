"""Evaluate our re-mined ensembles (mine.py output) on the authors' test traces,
with the same AV / MV / TRV / LRV rules as reevaluate.py.

Usage: python evaluate_remined.py <repo> <remine-dir> <case_study> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loaders  # noqa: E402
import stl  # noqa: E402

repo, rdir, cs, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
parts = {"lead_follower": [("testing_main", range(1, 201)), ("testing_additional", range(201, 401))],
         "traffic_cones": [("testing_main", range(2001, 2201)), ("testing_additional", range(4201, 4401))]}[cs]
safe, unsafe = [], []
for sub, idx in parts:
    s, u = loaders.collect(cs, repo / "data" / cs / "final_datasets" / sub, idx, 100)
    safe += s; unsafe += u
traces = [t for _, t in safe + unsafe]
is_unsafe = np.array([False] * len(safe) + [True] * len(unsafe))


def metrics(alarm):
    tp, fp = int((alarm & is_unsafe).sum()), int((alarm & ~is_unsafe).sum())
    fn, tn = int((~alarm & is_unsafe).sum()), int((~alarm & ~is_unsafe).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(msc=(fp + fn) / len(alarm), precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                tp=tp, fp=fp, fn=fn, tn=tn)


rows = []
for f in sorted(rdir.glob("ensemble_*.json"), key=lambda p: int(p.stem.split("_")[1])):
    d = json.loads(f.read_text())
    if len(d["formulas"]) < 10:
        continue
    trees = [stl.parse(x["scaled"]) for x in d["formulas"]]
    rob = np.array([[stl.robustness(t, tr) for tr in traces] for t in trees])
    sat = np.array([[stl.robustness(t, tr, boolean=True) >= 0 for tr in traces] for t in trees])
    single = [metrics(~s) for s in sat]
    av = {k: float(np.mean([s[k] for s in single])) for k in ("msc", "precision", "recall", "f1")}
    k = len(trees)
    mv = np.where(is_unsafe, sat.sum(0) < k / 2, (~sat).sum(0) >= k / 2)
    with np.errstate(invalid="ignore"):
        total = rob.sum(0)
    trv = np.where(is_unsafe, ~(total >= 0), total < 0)
    largest = rob[np.argmax(np.abs(rob), axis=0), np.arange(rob.shape[1])]
    rows.append(dict(ensemble=int(f.stem.split("_")[1]), seconds=d["seconds"], AV=av, MV=metrics(mv), TRV=metrics(trv),
                     LRV=metrics(largest < 0), TRV_nan_neutral=metrics(total < 0),
                     mean_length=float(np.mean([x["length"] for x in d["formulas"]])),
                     formulas=[x["scaled"] for x in d["formulas"]]))
    print(cs, rows[-1]["ensemble"], {m: round(rows[-1][m]["f1"], 3) for m in ("AV", "MV", "TRV", "LRV")}, flush=True)
out.write_text(json.dumps(rows, indent=1))
