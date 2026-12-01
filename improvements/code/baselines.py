"""Trivial references: the length-only rule and "always alarm".
Length-only: alarm if the prefix the monitor is shown is shorter than X steps, with X
chosen on the training runs under the paper's protocol. It needs to know where the
run will end, so it cannot be run step by step at all; we report it offline only."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from common import H
from mine_fair import CACHE
from evaluate import f1, auc

out = {}
for cs in ("lead_follower", "traffic_cones"):
    D = pickle.load(open(CACHE[cs], "rb"))
    def cuts(rows):
        return (np.array([r["tv"] - H for r in rows if r["unsafe"]]), np.array([r["n"] - H for r in rows if not r["unsafe"]]),
                [r["n"] for r in rows if not r["unsafe"]])
    cu, cs_, _ = cuts(D["train"])
    X = max(((f1((cu < x).sum(), (cs_ < x).sum(), (cu >= x).sum()), x) for x in np.unique(np.r_[cu, cs_]) + 1))[1]
    tu, ts, ns = cuts(D["test"])
    tp = int((tu < X).sum())
    paper = f1(tp, (ts < X).sum(), len(tu) - tp)
    fpr = float(np.mean([(tu[tu <= n] < X).mean() for n in ns]))       # safe run judged at crash-run lengths
    fair = f1(tp, fpr * len(ns), len(tu) - tp)
    always = f1(len(tu), len(ns), 0)
    out[cs] = dict(length_threshold=int(X), paper_f1=paper, paper_auc=auc(tu, ts), fair_f1=fair, fair_fpr=fpr,
                   recall=tp / len(tu), always_alarm_f1=always, online="not applicable (needs the run's final length)")
    print(cs, out[cs])
Path(__file__).parent.parent.joinpath("eval").mkdir(exist_ok=True)
Path(__file__).parent.parent.joinpath("eval", "baselines.json").write_text(json.dumps(out, indent=1))
