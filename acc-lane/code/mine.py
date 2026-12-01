"""Mine STL monitor ensembles for the ACC + lane-keeping system.

Same mining loop as the paper and as ../../improvements/code/mine_fair.py: 10 batches of
200 consecutive training runs, one formula per batch, per-batch min-max normalisation,
simulated annealing over the formula structure + Powell over its parameters, the authors'
class-balanced cost, formula length <= 7. Atomic predicates use all 10 observable signals.

Variants (what the training examples are, and which grammar):
  paper          paper grammar G/F/G[a:end]/F[a:end]; paper protocol: crash run cut H steps
                 before the violation, safe run cut H steps before its end
  paper_matched  paper grammar; safe run cut at a time drawn from the crash-run cut times
  pt_online      (ours) past-time grammar H[a]/O[a], a <= 3 s; length-matched cut + 3 random
                 "stay quiet" cuts per safe run + 2 extra positives per crash run (0.75 s, 1.5 s
                 earlier)
  pt_online_ma5  as pt_online, on 5-step moving-averaged sensor signals

Usage: python mine.py <variant> <ensemble 1..10>   -> results/<variant>/ensemble_<n>.json
"""
import json, math, random, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import ptstl, stl, sim  # noqa
from data import H, AMAX, load  # noqa
from prep import preprocess  # noqa

NV = len(sim.OBS)
MAX_LEN, BATCH = 7, 200
TIME_BOUNDS = (5, 300)        # a in G[a:end] / F[a:end], steps (0.5 s .. 30 s)
VARIANTS = {"paper": dict(grammar="paper", matched=False, online=0, pos=0, ma=1),
            "paper_matched": dict(grammar="paper", matched=True, online=0, pos=0, ma=1),
            "pt_online": dict(grammar="pt", matched=True, online=3, pos=2, ma=1),
            "pt_online_ma5": dict(grammar="pt", matched=True, online=3, pos=2, ma=5)}
SEEDS = [112488, 985088, 546601, 896940, 636390, 849677, 457172, 704427, 465296, 541041]


# ------------------------------------------------------------------ training examples
def examples(rows, crash_cuts, rng, matched, n_online, n_pos, amin=10):
    """List of (row, cut, unsafe). cut = number of samples the monitor has seen."""
    ex = []
    for r in rows:
        if r["unsafe"]:
            c = r["tv"] - H
            ex += [(r, c - int(j * H / 2), True) for j in range(n_pos + 1) if c - int(j * H / 2) > amin]
        else:
            if matched:
                ok = crash_cuts[crash_cuts <= r["n"]]
                ex.append((r, int(rng.choice(ok)), False))
            else:
                ex.append((r, r["n"] - H, False))
            ex += [(r, int(rng.integers(amin, r["n"] + 1)), False) for _ in range(n_online)]
    return ex


def normalise_ranges(arrs):
    allv = np.concatenate(arrs, axis=1)
    return [(float(allv[v].min()), float(allv[v].max())) for v in range(allv.shape[0])]


def norm(tr, rg):
    tr = tr.astype(np.float64).copy()
    for v, (lo, hi) in enumerate(rg):
        if hi != lo:
            tr[v] = (tr[v] - lo) / (hi - lo)
    return tr


# ------------------------------------------------------------------ grammars
class PT:
    """Past-time bounded STL (ours): x < c | not | and | or | H[a] | O[a]."""
    def random(self, rng, m):
        opts = ["pred"] + (["not", "hist", "once"] if m >= 2 else []) + (["and", "or"] if m >= 3 else [])
        c = rng.choice(opts)
        if c == "pred":
            return ("pred", rng.randrange(NV), rng.random())
        if c == "not":
            return ("not", self.random(rng, m - 1))
        if c in ("hist", "once"):
            return (c, rng.uniform(1, AMAX), self.random(rng, m - 1))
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
        return [f[1]] + v, [(1.0, float(AMAX))] + vb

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

    def rho(self, f, data):            # data [n_ex, NV, L]; verdict at the last sample
        return ptstl.signal(f, data)[:, -1]

    def text(self, f, rg):
        return ptstl.to_string(f, rg, sim.OBS)


class Paper:
    """The paper's grammar: x < c | not | and | or | G | F | G[a:end] | F[a:end], judged at t = 0."""
    def random(self, rng, m):
        opts = ["pred"] + (["not", "always", "eventually", "always_b", "eventually_b"] if m >= 2 else []) \
            + (["and", "or"] if m >= 3 else [])
        c = rng.choice(opts)
        if c == "pred":
            return ("pred", rng.randrange(NV), "<", rng.random())
        if c == "not":
            return ("not", self.random(rng, m - 1))
        if c in ("always", "eventually"):
            return (c, "0", "inf", self.random(rng, m - 1))
        if c in ("always_b", "eventually_b"):
            return (c[:-2], str(rng.uniform(*TIME_BOUNDS)), "end_trace", self.random(rng, m - 1))
        left = rng.randint(1, m - 2)
        return (c, self.random(rng, left), self.random(rng, m - 1 - left))

    def subtrees(self, f, path=()):
        yield path, f
        k = f[0]
        if k == "not":
            yield from self.subtrees(f[1], path + (1,))
        elif k in ("and", "or"):
            yield from self.subtrees(f[1], path + (1,)); yield from self.subtrees(f[2], path + (2,))
        elif k in ("always", "eventually"):
            yield from self.subtrees(f[3], path + (3,))

    def params(self, f):
        k = f[0]
        if k == "pred":
            return [f[3]], [(0.0, 1.0)]
        if k == "not":
            return self.params(f[1])
        if k in ("and", "or"):
            a, ab = self.params(f[1]); b, bb = self.params(f[2]); return a + b, ab + bb
        v, vb = self.params(f[3])
        return ([float(f[1])] + v, [TIME_BOUNDS] + vb) if f[2] == "end_trace" else (v, vb)

    def set(self, f, p):
        k = f[0]
        if k == "pred":
            return (k, f[1], f[2], float(p[0])), p[1:]
        if k == "not":
            c, p = self.set(f[1], p); return (k, c), p
        if k in ("and", "or"):
            a, p = self.set(f[1], p); b, p = self.set(f[2], p); return (k, a, b), p
        if f[2] == "end_trace":
            a, p = str(float(p[0])), p[1:]
        else:
            a = f[1]
        c, p = self.set(f[3], p)
        return (k, a, f[2], c), p

    def size(self, f):
        k = f[0]
        if k == "pred":
            return 1
        if k == "not":
            return 1 + self.size(f[1])
        if k in ("and", "or"):
            return 1 + self.size(f[1]) + self.size(f[2])
        return 1 + self.size(f[3])

    def rho(self, f, data):            # data: list of [NV, cut] prefixes
        return np.array([stl.robustness(f, t) for t in data])

    def string(self, f, rg=None, names=None):
        k = f[0]
        if k == "pred":
            c = f[3] if rg is None else f[3] * (rg[f[1]][1] - rg[f[1]][0]) + rg[f[1]][0]
            nm = names[f[1]] if names else f"pi[0][{f[1]}]"
            return f"( {nm} < {c:.6g} )"
        if k == "not":
            return f"not {self.string(f[1], rg, names)}"
        if k in ("and", "or"):
            return f"( {self.string(f[1], rg, names)} {k} {self.string(f[2], rg, names)} )"
        b = f"[{float(f[1]):.1f}:{f[2]}]" if f[2] == "end_trace" else ""
        return f"{k}{b} ( {self.string(f[3], rg, names)} )"

    def text(self, f, rg):
        return self.string(f, rg, sim.OBS)


def replace_at(f, path, new):
    if not path:
        return new
    lst = list(f); lst[path[0]] = replace_at(f[path[0]], path[1:], new); return tuple(lst)


# ------------------------------------------------------------------ search (as in the paper)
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


def batch_data(G, ex):
    """Normalised training data for one batch (ranges fitted on this batch only)."""
    prefixes = [r["trace"][:, :c] for r, c, _ in ex]
    rg = normalise_ranges(prefixes)
    if isinstance(G, PT):
        L = 3 * AMAX
        data = np.empty((len(ex), NV, L))
        for i, p in enumerate(prefixes):
            q = norm(p, rg)[:, -L:]
            data[i, :, L - q.shape[1]:] = q
            data[i, :, :L - q.shape[1]] = q[:, :1]
    else:
        data = [norm(p, rg) for p in prefixes]
    return data, rg


def mine_ensemble(rows, variant, seed, n_formulas=10, batch=BATCH, log=print):
    """rows: training runs (ordered). Returns the result dict that mine.py writes."""
    cfg = VARIANTS[variant]
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    if cfg["ma"] > 1:
        rows = [dict(r, trace=preprocess(r["trace"], ma_w=cfg["ma"])) for r in rows]
    crash_cuts = np.array([r["tv"] - H for r in rows if r["unsafe"]])
    G = PT() if cfg["grammar"] == "pt" else Paper()
    res = dict(variant=variant, cfg=cfg, seed=seed, formulas=[])
    t0 = time.time()
    for k in range(n_formulas):
        b = rows[k * batch: (k + 1) * batch]
        ex = examples(b, crash_cuts, nprng, cfg["matched"], cfg["online"], cfg["pos"])
        unsafe = np.array([u for _, _, u in ex])
        data, rg = batch_data(G, ex)
        t1 = time.time()
        f, c, m, ch = mine_formula(G, data, unsafe, rng, nprng)
        rec = dict(batch=k, n_safe_ex=int((~unsafe).sum()), n_unsafe_ex=int(unsafe.sum()), cost=c, train_msc=m,
                   changes=ch, seconds=time.time() - t1, ranges=rg, text=G.text(f, rg), length=G.size(f))
        rec["formula"] = ptstl.to_json(f) if cfg["grammar"] == "pt" else G.string(f)
        res["formulas"].append(rec)
        log(variant, seed, k, f"cost {c:.3f} msc {m:.3f} {rec['seconds']:.0f}s", rec["text"])
    res["seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    variant, ens = sys.argv[1], int(sys.argv[2])
    rows = load()["train"]
    res = mine_ensemble(rows, variant, SEEDS[ens - 1] if ens <= 10 else 1000 + ens,
                        log=lambda *a: print(*a, flush=True))
    out = HERE.parent / "results" / variant; out.mkdir(parents=True, exist_ok=True)
    (out / f"ensemble_{ens}.json").write_text(json.dumps(res, indent=1))
