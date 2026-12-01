"""Item 2: run every shipped ensemble step by step on every test trace.
At each prefix length k (every step) we evaluate each formula at time 0 on
trace[:, :k], exactly as the paper does on its one fixed prefix (length n - h).
Unsafe traces are monitored up to the violation; safe traces over their full length.
Saves per-trace robustness matrices [ensemble, formula, k]."""
import pickle, sys, time
from multiprocessing import Pool
import numpy as np
from common import *

cs = sys.argv[1]
STRIDE = 1
ENS = ensembles(cs)
ROWS = full_traces(cs)


def work(i):
    r = ROWS[i]
    tr = r["trace"]
    end = r["tv"] if r["unsafe"] else r["n"]
    ks = list(range(STRIDE, end + 1, STRIDE))
    if ks[-1] != end:
        ks.append(end)
    if r["unsafe"]:
        ks = sorted(set(ks) | {end - 100})     # also the paper's own cut point (h = 100)
    else:
        ks = sorted(set(ks) | {r["n"] - 100})
    rob = np.empty((len(ENS), len(ENS[0]), len(ks)))
    for j, k in enumerate(ks):
        sub = tr[:, :k]
        for e, forms in enumerate(ENS):
            for f, node in enumerate(forms):
                rob[e, f, j] = stl.robustness(node, sub)
    return dict(id=r["id"], unsafe=r["unsafe"], tv=r["tv"], n=r["n"], ks=np.array(ks), rob=rob)


if __name__ == "__main__":
    t = time.time()
    with Pool(4) as p:
        out = p.map(work, range(len(ROWS)), chunksize=4)
    pickle.dump(out, open(f"online_{cs}.pkl", "wb"))
    print(cs, "done", time.time() - t)
