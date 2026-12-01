"""Generate (or load the cached) training and test runs of the ACC + lane-keeping system.

rows: dict(id, trace [10 observable signals, N], hidden [5, N], n, tv, unsafe, info)
tv = index of the first violation of the hidden safety rule (None if safe).
Train = seeds 0..1999, test = seeds 100000..100999, so the two sets never overlap.
"""
import os, pickle
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import sim

CACHE = Path(os.environ.get("ACC_CACHE", "/home/claude/work/acc_lane.pkl"))
H = 15                       # prediction horizon: 15 steps = 1.5 s (judge crash runs 1.5 s before the violation)
AMAX = 30                    # longest past window for the past-time grammar: 3 s (as in our improvements)
N_TRAIN, N_TEST = 2000, 1000


def _row(seed):
    obs, hid, info = sim.simulate(seed)
    return dict(id=f"run/{seed}", trace=obs.astype(np.float64), hidden=hid.astype(np.float32), n=obs.shape[1],
                tv=info["tv"], unsafe=info["tv"] is not None, info=info)


def build(n_train=N_TRAIN, n_test=N_TEST, procs=4):
    with Pool(procs) as p:
        train = p.map(_row, range(n_train), chunksize=20)
        test = p.map(_row, range(100000, 100000 + n_test), chunksize=20)
    return dict(train=train, test=test)


def load():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    d = build()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(d, open(CACHE, "wb"))
    return d


if __name__ == "__main__":
    d = load()
    for k in ("train", "test"):
        u = [r for r in d[k] if r["unsafe"]]
        print(k, len(d[k]), "unsafe", len(u), f"{len(u) / len(d[k]):.3f}",
              "early (tv<=H+10)", sum(r["tv"] <= H + 10 for r in u))
