"""Re-mine ensembles without the length shortcut.

Same mining loop as the paper (and as ../../reproduction/mine.py): 10 batches of
200 consecutive training runs, one formula per batch, per-batch min-max
normalisation, simulated annealing over formula structure + Powell over
parameters, the authors' class-balanced cost, formula length <= 7.

What changes is the training data and (optionally) the grammar:
  * Length-matched training examples. A crash run is judged h steps before the
    crash, as in the paper. A safe run is judged at a time drawn from the crash
    runs' judgement times (variant "matched"), plus, with --online N, N more
    times drawn uniformly over the run so the formula must stay quiet over
    the whole safe run. With --pos K, crash runs also give K extra examples
    at 0.5h, 1h, ... before the usual cut (more positives; TC batches have ~11).
  * Grammar "paper": the paper's G/F/G[a:end]/F[a:end] (absolute time windows).
    Grammar "pt": past-time bounded operators H[a]/O[a] over the last a steps only.
  * --ma W: causal W-step moving average on the sensor signals (train and test).

Usage: python mine_fair.py <case> <variant-name> <ensemble 1..10> [--grammar pt|paper]
       [--online N] [--pos K] [--ma W]
Writes results/<case>/<variant-name>/ensemble_<n>.json
"""
import argparse, json, math, pickle, random, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "/mnt/project-files/predictive-monitoring/reproduction")
import ptstl  # noqa
from common import H, VARS  # noqa
from prep import preprocess  # noqa

AMAX = {"lead_follower": 300, "traffic_cones": 100}     # longest past window: 3 s in both scenarios
SEEDS = {"traffic_cones": [731454, 3599, 240612, 953367, 223171, 497659, 50403, 534437, 120668, 894631],
         "lead_follower": [112488, 985088, 546601, 896940, 636390, 849677, 457172, 704427, 465296, 541041]}
MAX_LEN, BATCH = 7, 200
CACHE = {"lead_follower": "/home/claude/work/lf.pkl", "traffic_cones": "/home/claude/work/tc.pkl"}


# ------------------------------------------------------------------ examples
def examples(rows, crash_cuts, rng, n_online, n_pos, amin):
    """List of (row, cut, unsafe). cut = number of samples the monitor has seen."""
    ex = []
    for r in rows:
        if r["unsafe"]:
            c = r["tv"] - H
            ex += [(r, c - int(j * H / 2), True) for j in range(n_pos + 1) if c - int(j * H / 2) > amin]
        else:
            ok = crash_cuts[crash_cuts <= r["n"]]
            ex.append((r, int(rng.choice(ok)), False))
            ex += [(r, int(rng.integers(amin, r["n"] + 1)), False) for _ in range(n_online)]
    return ex


def normalise_ranges(arrs, nvar):
    allv = np.concatenate(arrs, axis=1)
    rg = []
    for v in range(nvar):
        x = allv[v][(allv[v] != 99999.99) & np.isfinite(allv[v])]
        rg.append((float(x.min()), float(x.max())) if len(x) else (0.0, 1.0))
    return rg


def norm(tr, rg):
    tr = tr.astype(np.float64).copy()
    for v, (lo, hi) in enumerate(rg):
        if hi != lo:
            m = tr[v] != 99999.99
            tr[v, m] = (tr[v, m] - lo) / (hi - lo)
    return tr


# ------------------------------------------------------------------ past-time grammar
class PT:
    def __init__(self, nvars, amax):
        self.nv, self.amax = nvars, amax

    def random(self, rng, m):
        opts = ["pred"] + (["not", "hist", "once"] if m >= 2 else []) + (["and", "or"] if m >= 3 else [])
        c = rng.choice(opts)
        if c == "pred":
            return ("pred", rng.randrange(self.nv), rng.random())
        if c == "not":
            return ("not", self.random(rng, m - 1))
        if c in ("hist", "once"):
            return (c, rng.uniform(1, self.amax), self.random(rng, m - 1))
        left = rng.randint(1, m - 2)
        return (c, self.random(rng, left), self.random(rng, m - 1 - left))

    def subtrees(self, f, path=()):
        yield path, f
        if f[0] == "not":
            yield from self.subtrees(f[1], path + (1,))
        elif f[0] in ("and", "or"):
            yield from self.subtrees(f[1], path + (1,)); yield from self.subtrees(f[2], path + (2,))
        elif f[0] in ("hist", "once"):
            yield from self.subtrees(f[2], path + (2,))

    def params(self, f):
        k = f[0]
        if k == "pred":
            return [f[2]], [(0.0, 1.0)]
        if k == "not":
            return self.params(f[1])
        if k in ("and", "or"):
            a, ab = self.params(f[1]); b, bb = self.params(f[2]); return a + b, ab + bb
        v, vb = self.params(f[2])
        return [f[1]] + v, [(1.0, float(self.amax))] + vb

    def set(self, f, p):
        k = f[0]
        if k == "pred":
            return (k, f[1], float(p[0])), p[1:]
        if k == "not":
            c, p = self.set(f[1], p); return (k, c), p
        if k in ("and", "or"):
            a, p = self.set(f[1], p); b, p = self.set(f[2], p); return (k, a, b), p
        a, p = float(p[0]), p[1:]
        c, p = self.set(f[2], p)
        return (k, a, c), p

    def size(self, f):
        return ptstl.size(f)

    def rho(self, f, data):
        X = data           # [n_ex, nvar, L]; the verdict is the last sample
        return ptstl.signal(f, X)[:, -1]


def replace_at(f, path, new):
    if not path:
        return new
    lst = list(f); lst[path[0]] = replace_at(f[path[0]], path[1:], new); return tuple(lst)


# ------------------------------------------------------------------ paper grammar (via reproduction/mine.py)
class Paper:
    def __init__(self, cs):
        import mine
        mine.CASE = cs; mine.PRED_VARS = VARS[cs]; mine.TIME_BOUNDS = mine.CONFIG[cs]["time"]
        self.m = mine
        import stl
        self.stl = stl

    def random(self, rng, m):
        return self.m.random_formula(rng, m)

    def subtrees(self, f):
        return self.m.subtrees(f)

    def params(self, f):
        return self.m.get_params(f)

    def set(self, f, p):
        return self.m.set_params(f, p)

    def size(self, f):
        return self.m.size(f)

    def rho(self, f, data):
        return np.array([self.stl.robustness(f, t) for t in data])


# ------------------------------------------------------------------ search (same as the paper / mine.py)
def cost(G, f, data, unsafe):
    rho = G.rho(f, data)
    with np.errstate(invalid="ignore"):
        fp = (~unsafe) & (rho < 0); fn = unsafe & (rho >= 0)
    rfp, rfn = fp.sum() / max(1, (~unsafe).sum()), fn.sum() / max(1, unsafe.sum())
    a = np.abs(rho[fp]).mean() if fp.any() else 0.0
    b = rho[fn].mean() if fn.any() else 0.0
    c = 0.5 * (a + b) + rfp + rfn + (2 if rfn > 0.7 else 0) + (2 if rfp > 0.7 else 0)
    if not np.isfinite(c):
        c = 1e6
    return float(c), float((fp.sum() + fn.sum()) / len(rho))


def fit(G, f, data, unsafe, nprng):
    x0, bounds = G.params(f)
    if not x0:
        return (f,) + cost(G, f, data, unsafe)
    x0 = [nprng.uniform(lo, hi) for lo, hi in bounds]
    best = {"c": math.inf, "x": x0}

    def obj(x):
        c, _ = cost(G, G.set(f, list(x))[0], data, unsafe)
        if c < best["c"]:
            best.update(c=c, x=list(x))
        return c
    minimize(obj, x0, method="Powell", bounds=bounds, options={"maxfev": 8 * len(x0), "xtol": 0.1, "ftol": 0.1})
    g = G.set(f, best["x"])[0]
    return (g,) + cost(G, g, data, unsafe)


def mutate(G, f, rng):
    path, sub = rng.choice(list(G.subtrees(f)))
    return replace_at(f, path, G.random(rng, MAX_LEN - (G.size(f) - G.size(sub))))


def mine_formula(G, data, unsafe, rng, nprng, max_changes=50, eps=0.05):
    cur, cc, cm = fit(G, G.random(rng, MAX_LEN), data, unsafe, nprng)
    best, bc, bm = cur, cc, cm
    T, ch = 10000.0, 0
    while not (bc < eps or bm < 0.01) and ch < max_changes:
        n_it, k = min(100, 1e5 / T), 0
        while k < n_it and ch < max_changes:
            k += 1; ch += 1
            new, c, m = fit(G, mutate(G, cur, rng), data, unsafe, nprng)
            if c <= cc or rng.random() < math.exp(-(c - cc) / T):
                cur, cc, cm = new, c, m
            if c < bc:
                best, bc, bm = new, c, m
            if bc < eps or bm < 0.01:
                break
        T *= 0.8
    return best, bc, bm, ch


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("variant"); ap.add_argument("ens", type=int)
    ap.add_argument("--grammar", default="pt"); ap.add_argument("--online", type=int, default=0)
    ap.add_argument("--pos", type=int, default=0); ap.add_argument("--ma", type=int, default=1)
    a = ap.parse_args()
    cs = a.case
    D = pickle.load(open(CACHE[cs], "rb"))["train"]
    rows = sorted(D, key=lambda r: int(r["id"].split("/")[-1]))
    seed = SEEDS[cs][a.ens - 1] if a.ens <= 10 else 1000 + a.ens
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    crash_cuts = np.array([r["tv"] - H for r in rows if r["unsafe"]])
    amax = AMAX[cs]
    if a.ma > 1:
        rows = [dict(r, trace=preprocess(cs, r["trace"], ma_w=a.ma)) for r in rows]
    G = PT(len(VARS[cs]), amax) if a.grammar == "pt" else Paper(cs)
    out = HERE.parent / "results" / cs / a.variant; out.mkdir(parents=True, exist_ok=True)
    res = dict(case=cs, variant=a.variant, args=vars(a), seed=seed, formulas=[])
    t0 = time.time()
    for k in range(10):
        batch = [r for r in rows if k * BATCH <= int(r["id"].split("/")[-1]) < (k + 1) * BATCH]
        ex = examples(batch, crash_cuts, nprng, a.online, a.pos, amin=10)
        prefixes = [r["trace"][:, :c] for r, c, _ in ex]
        unsafe = np.array([u for _, _, u in ex])
        rg = normalise_ranges(prefixes, prefixes[0].shape[0])
        if a.grammar == "pt":
            L = 3 * amax
            data = np.empty((len(ex), len(VARS[cs]), L))
            for i, p in enumerate(prefixes):
                q = norm(p[VARS[cs]], [rg[v] for v in VARS[cs]])[:, -L:]
                data[i, :, L - q.shape[1]:] = q
                data[i, :, :L - q.shape[1]] = q[:, :1]
        else:
            data = [norm(p, rg) for p in prefixes]
        t1 = time.time()
        f, c, m, ch = mine_formula(G, data, unsafe, rng, nprng)
        rec = dict(batch=k, n_safe_ex=int((~unsafe).sum()), n_unsafe_ex=int(unsafe.sum()), cost=c, train_msc=m,
                   changes=ch, seconds=time.time() - t1, ranges=rg)
        if a.grammar == "pt":
            rec.update(formula=ptstl.to_json(f), text=ptstl.to_string(f, [rg[v] for v in VARS[cs]], [f"x{v}" for v in VARS[cs]]),
                       span=ptstl.span(f), length=ptstl.size(f))
        else:
            rec.update(formula=G.m.to_string(f), text=G.m.to_string(f, rg), length=G.m.size(f))
        res["formulas"].append(rec)
        print(cs, a.variant, a.ens, k, f"cost {c:.3f} msc {m:.3f} {rec['seconds']:.0f}s", rec["text"], flush=True)
    res["seconds"] = time.time() - t0
    (out / f"ensemble_{a.ens}.json").write_text(json.dumps(res, indent=1))
