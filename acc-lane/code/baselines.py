"""Trivial references: the length-only rule and "always alarm" (offline only).
Length-only: alarm if the prefix the monitor is shown is shorter than X steps, X chosen on
the training runs under the paper's protocol. Our runs all last 40 s, yet under the paper's
protocol safe runs are always judged at 38.5 s and violating runs earlier, so this rule
still works there. It needs to know where the run will be judged, so it cannot run online."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from data import H, load  # noqa
from evaluate import f1, auc  # noqa

D = load()


def cuts(rows):
    return (np.array([r["tv"] - H for r in rows if r["unsafe"]]), np.array([r["n"] - H for r in rows if not r["unsafe"]]),
            [r["n"] for r in rows if not r["unsafe"]])


cu, cs_, _ = cuts(D["train"])
X = max(((f1((cu < x).sum(), (cs_ < x).sum(), (cu >= x).sum()), x) for x in np.unique(np.r_[cu, cs_]) + 1))[1]
tu, ts, ns = cuts(D["test"])
tp = int((tu < X).sum())
fpr = float(np.mean([(tu[tu <= n] < X).mean() for n in ns]))
out = dict(length_threshold=int(X), paper_f1=f1(tp, (ts < X).sum(), len(tu) - tp), paper_auc=auc(tu, ts),
           fair_f1=f1(tp, fpr * len(ns), len(tu) - tp), fair_fpr=fpr, recall=tp / len(tu),
           always_alarm_f1=f1(len(tu), len(ns), 0), online="not applicable (needs the judgement time)")
print(out)
(Path(__file__).parent.parent / "eval").mkdir(exist_ok=True)
(Path(__file__).parent.parent / "eval" / "baselines.json").write_text(json.dumps(out, indent=1))
