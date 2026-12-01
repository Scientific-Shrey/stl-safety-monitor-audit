"""Our re-implementation of ObSTLearn's mining loop, used to re-mine the
Traffic Cones ensembles from scratch.

Follows experiments/traffic_cones/experiment_traffic_cones.py and
syn_guided_obj_fun.py of the authors' repo:
  * 10 batches = consecutive trace indices [0,200), [200,400), ... of training_main
    (natural ~5% unsafe share), signals min-max normalised per batch;
  * grammar: G phi | F phi | G[a:end] phi | F[a:end] phi | phi and phi | phi or phi
    | not phi | x_k < c, over the 10 observable TC signals; a in [50,200], c in [0,1];
    formula length <= 7;
  * cost = FPR + FNR + 0.5*(mean |rho| of misclassified safe + mean rho of
    misclassified unsafe) + 2 if FPR > 0.7 + 2 if FNR > 0.7   (metrics.compute_obj_fun);
  * Powell with random start, maxfev = 8 * #params, xtol = ftol = 0.1;
  * simulated annealing: T0 = 10000, T *= 0.8, min(100, 1e5/T) moves per temperature,
    at most 50 moves; stop when cost < 0.05 or misclassification < 1%.
Simplifications: mutation = replace a random subtree with a random subtree (the
authors also use syntax-guided loosen/strengthen rules); no parameter cache.

Lead-Follower uses the same loop with its own predicates and a in [50,600].

Usage: python mine.py <repo> <out-dir> <ensemble-number 1..30> [traffic_cones|lead_follower]
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import loaders  # noqa: E402
import stl  # noqa: E402

CONFIG = {
    # observable predicates, bounds for a in G[a:end]/F[a:end], seeds of the 10 ensembles (from the authors' scripts)
    "traffic_cones": dict(vars=[15, 19, 20, 21, 23, 24, 25, 27, 28, 17], time=(50, 200),
                          seeds=[731454, 3599, 240612, 953367, 223171, 497659, 50403, 534437, 120668, 894631]),
    "lead_follower": dict(vars=[3, 4, 17, 18, 19, 21, 22, 23, 24, 25], time=(50, 600),
                          seeds=[112488, 985088, 546601, 896940, 636390, 849677, 457172, 704427, 465296, 541041]),
}
CASE = "traffic_cones"
PRED_VARS = CONFIG[CASE]["vars"]
TIME_BOUNDS = CONFIG[CASE]["time"]
MAX_LEN = 7
HORIZON = 100
BATCH = 200


# ---------- formulas: nested tuples compatible with stl.py, with parameter slots ----------
# ("pred", var, "<", c) | ("not", f) | ("and"/"or", f, g) | ("always"/"eventually", a, b, f)

def size(f):
    k = f[0]
    if k == "pred":
        return 1
    if k == "not":
        return 1 + size(f[1])
    if k in ("and", "or"):
        return 1 + size(f[1]) + size(f[2])
    return 1 + size(f[3])


def random_formula(rng, max_size):
    opts = ["pred"]
    if max_size >= 2:
        opts += ["not", "always", "eventually", "always_b", "eventually_b"]
    if max_size >= 3:
        opts += ["and", "or"]
    c = rng.choice(opts)
    if c == "pred":
        return ("pred", rng.choice(PRED_VARS), "<", rng.random())
    if c == "not":
        return ("not", random_formula(rng, max_size - 1))
    if c in ("always", "eventually"):
        return (c, "0", "inf", random_formula(rng, max_size - 1))
    if c in ("always_b", "eventually_b"):
        return (c[:-2], str(rng.uniform(*TIME_BOUNDS)), "end_trace", random_formula(rng, max_size - 1))
    left = rng.randint(1, max_size - 2)
    return (c, random_formula(rng, left), random_formula(rng, max_size - 1 - left))


def subtrees(f, path=()):
    yield path, f
    k = f[0]
    if k == "not":
        yield from subtrees(f[1], path + (1,))
    elif k in ("and", "or"):
        yield from subtrees(f[1], path + (1,))
        yield from subtrees(f[2], path + (2,))
    elif k in ("always", "eventually"):
        yield from subtrees(f[3], path + (3,))


def replace_at(f, path, new):
    if not path:
        return new
    lst = list(f)
    lst[path[0]] = replace_at(f[path[0]], path[1:], new)
    return tuple(lst)


def mutate(f, rng):
    path, sub = rng.choice(list(subtrees(f)))
    budget = MAX_LEN - (size(f) - size(sub))
    return replace_at(f, path, random_formula(rng, budget))


def get_params(f):
    """(values, bounds) of the free parameters, in a fixed traversal order."""
    k = f[0]
    if k == "pred":
        return [f[3]], [(0.0, 1.0)]
    if k == "not":
        return get_params(f[1])
    if k in ("and", "or"):
        a, ab = get_params(f[1]); b, bb = get_params(f[2])
        return a + b, ab + bb
    v, vb = get_params(f[3])
    if f[2] == "end_trace":
        return [float(f[1])] + v, [TIME_BOUNDS] + vb
    return v, vb


def set_params(f, p):
    k = f[0]
    if k == "pred":
        return (k, f[1], f[2], float(p[0])), p[1:]
    if k == "not":
        c, p = set_params(f[1], p)
        return (k, c), p
    if k in ("and", "or"):
        a, p = set_params(f[1], p); b, p = set_params(f[2], p)
        return (k, a, b), p
    if f[2] == "end_trace":
        a, p = str(float(p[0])), p[1:]
    else:
        a = f[1]
    c, p = set_params(f[3], p)
    return (k, a, f[2], c), p


def to_string(f, ranges=None):
    k = f[0]
    if k == "pred":
        c = f[3] if ranges is None else f[3] * (ranges[f[1]][1] - ranges[f[1]][0]) + ranges[f[1]][0]
        return f"( pi[0][{f[1]}] < {c} )"
    if k == "not":
        return f"not {to_string(f[1], ranges)}"
    if k in ("and", "or"):
        return f"( {to_string(f[1], ranges)} {k} {to_string(f[2], ranges)} )"
    b = f"[{f[1]}:{f[2]}]" if f[2] == "end_trace" else ""
    return f"{k}{b} ( {to_string(f[3], ranges)} )"


# ---------- data ----------
def load_batch(repo, k):
    folder = repo / f"data/{CASE}/final_datasets/training_main"
    safe, unsafe = loaders.collect(CASE, folder, range(k * BATCH, (k + 1) * BATCH), HORIZON)
    traces = [t for _, t in safe + unsafe]
    lab = np.array([False] * len(safe) + [True] * len(unsafe))
    allv = np.concatenate(traces, axis=1)
    ranges = []
    for v in range(allv.shape[0]):
        x = allv[v][allv[v] != loaders.UNKNOWN]
        ranges.append((float(x.min()), float(x.max())) if len(x) else (0.0, loaders.UNKNOWN))
    norm = []
    for t in traces:
        t = t.copy()
        for v, (lo, hi) in enumerate(ranges):
            if hi != lo:
                m = t[v] != loaders.UNKNOWN
                t[v, m] = (t[v, m] - lo) / (hi - lo)
        norm.append(t)
    return norm, lab, ranges


# ---------- cost ----------
def cost(f, traces, unsafe):
    rho = np.array([stl.robustness(f, t) for t in traces])
    with np.errstate(invalid="ignore"):
        fp = (~unsafe) & (rho < 0)       # safe trace violates the formula -> false alarm
        fn = unsafe & (rho >= 0)          # unsafe trace satisfies the formula -> missed
    rfp, rfn = fp.sum() / max(1, (~unsafe).sum()), fn.sum() / max(1, unsafe.sum())
    a = np.abs(rho[fp]).mean() if fp.any() else 0.0
    b = rho[fn].mean() if fn.any() else 0.0
    c = 0.5 * (a + b) + rfp + rfn + (2 if rfn > 0.7 else 0) + (2 if rfp > 0.7 else 0)
    if not np.isfinite(c):
        c = 1e6
    msc = (fp.sum() + fn.sum()) / len(rho)
    return float(c), float(msc)


def fit(f, traces, unsafe, np_rng):
    x0, bounds = get_params(f)
    if not x0:
        return (f,) + cost(f, traces, unsafe)
    x0 = [np_rng.uniform(lo, hi) for lo, hi in bounds]
    best = {"c": math.inf, "x": x0}

    def obj(x):
        c, _ = cost(set_params(f, list(x))[0], traces, unsafe)
        if c < best["c"]:
            best.update(c=c, x=list(x))
        return c

    minimize(obj, x0, method="Powell", bounds=bounds,
             options={"maxfev": 8 * len(x0), "xtol": 0.1, "ftol": 0.1})
    g = set_params(f, best["x"])[0]
    return (g,) + cost(g, traces, unsafe)


def mine_formula(traces, unsafe, rng, np_rng, max_changes=50, eps=0.05):
    cur = random_formula(rng, MAX_LEN)
    cur, cur_c, cur_m = fit(cur, traces, unsafe, np_rng)
    best, best_c, best_m = cur, cur_c, cur_m
    T, changes = 10000.0, 0
    stop = lambda: best_c < eps or best_m < 0.01
    while not stop() and changes < max_changes:
        n_it = min(100, 1e5 / T)
        k = 0
        while k < n_it and changes < max_changes:
            k += 1; changes += 1
            new, c, m = fit(mutate(cur, rng), traces, unsafe, np_rng)
            if c <= cur_c or rng.random() < math.exp(-(c - cur_c) / T):
                cur, cur_c, cur_m = new, c, m
            if c < best_c:
                best, best_c, best_m = new, c, m
            if stop():
                break
        T *= 0.8
    return best, best_c, best_m, changes


if __name__ == "__main__":
    repo, out, ens = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    if len(sys.argv) > 4:
        CASE = sys.argv[4]
        PRED_VARS, TIME_BOUNDS = CONFIG[CASE]["vars"], CONFIG[CASE]["time"]
    out.mkdir(parents=True, exist_ok=True)
    # ensembles 1-10 use the authors' seeds; extra repetitions (11+) use new seeds
    seed = CONFIG[CASE]["seeds"][ens - 1] if ens <= 10 else 1000 + ens
    rng, np_rng = random.Random(seed), np.random.default_rng(seed)
    t0 = time.time()
    rows = []
    for k in range(10):
        traces, unsafe, ranges = load_batch(repo, k)
        t1 = time.time()
        f, c, m, ch = mine_formula(traces, unsafe, rng, np_rng)
        rows.append(dict(formula_index=k + 1, batch=[k * BATCH, (k + 1) * BATCH], n_safe=int((~unsafe).sum()),
                         n_unsafe=int(unsafe.sum()), cost=c, train_msc=m, changes=ch, seconds=time.time() - t1,
                         normalized=to_string(f), scaled=to_string(f, ranges), length=size(f)))
        print(ens, k + 1, f"cost {c:.3f} msc {m:.3f} {time.time() - t1:.0f}s", rows[-1]["scaled"], flush=True)
        (out / f"ensemble_{ens}.json").write_text(json.dumps(dict(case_study=CASE, seed=seed, seconds=time.time() - t0, formulas=rows), indent=1))
