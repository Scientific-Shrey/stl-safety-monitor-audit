"""Self-contained predictive STL monitor pipeline (our CS637 extension, applied to our own systems).

Mining follows the paper (Nesterini et al., ICCPS 2025) and our earlier re-implementation:
10 batches of 200 training runs, one formula per batch, per-batch min-max normalisation,
simulated annealing over formula structure + Powell over parameters, the authors'
class-balanced cost, formula length <= 7, Total Robustness Voting (TRV) over the 10 formulas.

Two grammars:
  "paper": G, F, G[a:end], F[a:end] evaluated at time 0 of the prefix (absolute time windows).
  "pt"   : past-time bounded H[a] / O[a] over the last a steps (our length-free grammar).
Training examples ("protocol"):
  "paper" : unsafe runs cut H steps before the violation, safe runs H steps before their end.
  "online": unsafe runs cut H, 1.5H, 2H before the violation; safe runs cut at crash-run
            cut lengths ("length-matched") plus 3 random cuts ("stay quiet here").
"""
import math, random
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.optimize import minimize

MAX_LEN, BATCH, N_FORM = 7, 200, 10


# ====================================================================== formulas
def _causal(sig, a, op):
    """Past-time window: out[..., i] = op(sig[..., max(0, i-a) .. i])."""
    a = int(round(a))
    if a <= 0:
        return sig
    pad = np.repeat(sig[..., :1], a, axis=-1)
    xp = np.concatenate([pad, sig], axis=-1)
    s = a + 1
    f = minimum_filter1d if op == "min" else maximum_filter1d
    return f(xp, s, axis=-1, mode="nearest")[..., s // 2: s // 2 + sig.shape[-1]]


def _suffix(sig, a, op, valid):
    """Paper window [t+a, end of prefix]: masked suffix min/max, shifted by a. sig [B, L]."""
    ident = np.inf if op == "min" else -np.inf
    s = np.where(valid, sig, ident)
    acc = (np.minimum if op == "min" else np.maximum).accumulate(s[:, ::-1], axis=1)[:, ::-1]
    a = int(round(a)); out = np.full_like(s, ident)
    if a < s.shape[1]:
        out[:, :s.shape[1] - a] = acc[:, a:]
    return out


def signal(f, X, valid=None):
    """Robustness signal. X [..., var, time]. For paper operators pass valid [B, L] (prefix mask)."""
    k = f[0]
    if k == "pred":
        return f[2] - X[..., f[1], :]
    if k == "not":
        return -signal(f[1], X, valid)
    if k in ("and", "or"):
        l, r = signal(f[1], X, valid), signal(f[2], X, valid)
        return np.minimum(l, r) if k == "and" else np.maximum(l, r)
    s = signal(f[2], X, valid)
    if k in ("hist", "once"):
        return _causal(s, f[1], "min" if k == "hist" else "max")
    return _suffix(s, f[1], "min" if k == "G" else "max", valid)      # "G" / "F" with a=0 means whole prefix


def size(f):
    k = f[0]
    if k == "pred":
        return 1
    if k == "not":
        return 1 + size(f[1])
    if k in ("and", "or"):
        return 1 + size(f[1]) + size(f[2])
    return 1 + size(f[2])


def to_string(f, ranges, names):
    k = f[0]
    if k == "pred":
        lo, hi = ranges[f[1]]
        return f"{names[f[1]]} < {f[2] * (hi - lo) + lo:.4g}"
    if k == "not":
        return f"not ({to_string(f[1], ranges, names)})"
    if k in ("and", "or"):
        return f"({to_string(f[1], ranges, names)}) {k} ({to_string(f[2], ranges, names)})"
    if k in ("hist", "once"):
        return f"{'H' if k == 'hist' else 'O'}[{int(round(f[1]))}] ({to_string(f[2], ranges, names)})"
    a = int(round(f[1]))
    return f"{k}{'' if a == 0 else f'[{a}:end]'} ({to_string(f[2], ranges, names)})"


def to_json(f):
    return list(f) if f[0] == "pred" else [f[0]] + [to_json(x) if isinstance(x, tuple) else x for x in f[1:]]


def from_json(j):
    if j[0] == "pred":
        return ("pred", int(j[1]), float(j[2]))
    return tuple([j[0]] + [from_json(x) if isinstance(x, list) else x for x in j[1:]])


class Grammar:
    """kind = "pt" (H/O over the last <= amax steps) or "paper" (G/F/G[a:end]/F[a:end], a in tb)."""
    def __init__(self, kind, nv, amax, tb):
        self.kind, self.nv, self.amax, self.tb = kind, nv, amax, tb

    def random(self, rng, m):
        temporal = ["hist", "once"] if self.kind == "pt" else ["G", "F", "Gb", "Fb"]
        opts = ["pred"] + (["not"] + temporal if m >= 2 else []) + (["and", "or"] if m >= 3 else [])
        c = rng.choice(opts)
        if c == "pred":
            return ("pred", rng.randrange(self.nv), rng.random())
        if c == "not":
            return ("not", self.random(rng, m - 1))
        if c in ("hist", "once"):
            return (c, rng.uniform(1, self.amax), self.random(rng, m - 1))
        if c in ("G", "F"):
            return (c, 0.0, self.random(rng, m - 1))
        if c in ("Gb", "Fb"):
            return (c[0], rng.uniform(*self.tb), self.random(rng, m - 1))
        left = rng.randint(1, m - 2)
        return (c, self.random(rng, left), self.random(rng, m - 1 - left))

    def subtrees(self, f, path=()):
        yield path, f
        if f[0] == "not":
            yield from self.subtrees(f[1], path + (1,))
        elif f[0] in ("and", "or"):
            yield from self.subtrees(f[1], path + (1,)); yield from self.subtrees(f[2], path + (2,))
        elif f[0] != "pred":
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
        if k in ("hist", "once"):
            return [f[1]] + v, [(1.0, float(self.amax))] + vb
        if f[1] == 0.0:
            return v, vb                       # plain G / F: no time parameter
        return [f[1]] + v, [self.tb] + vb

    def set(self, f, p):
        k = f[0]
        if k == "pred":
            return (k, f[1], float(p[0])), p[1:]
        if k == "not":
            c, p = self.set(f[1], p); return (k, c), p
        if k in ("and", "or"):
            a, p = self.set(f[1], p); b, p = self.set(f[2], p); return (k, a, b), p
        if k in ("G", "F") and f[1] == 0.0:
            a = 0.0
        else:
            a, p = max(float(p[0]), 1e-6), p[1:]
        c, p = self.set(f[2], p)
        return (k, a, c), p


def _replace(f, path, new):
    if not path:
        return new
    l = list(f); l[path[0]] = _replace(f[path[0]], path[1:], new); return tuple(l)


# ====================================================================== mining
def cost(rho, unsafe):
    with np.errstate(invalid="ignore"):
        fp = (~unsafe) & (rho < 0); fn = unsafe & (rho >= 0)
    rfp, rfn = fp.sum() / max(1, (~unsafe).sum()), fn.sum() / max(1, unsafe.sum())
    a = np.abs(rho[fp]).mean() if fp.any() else 0.0
    b = rho[fn].mean() if fn.any() else 0.0
    c = 0.5 * (a + b) + rfp + rfn + (2 if rfn > 0.7 else 0) + (2 if rfp > 0.7 else 0)
    return (float(c) if np.isfinite(c) else 1e6), float((fp.sum() + fn.sum()) / len(rho))


class Miner:
    def __init__(self, G, data, unsafe, valid=None):
        self.G, self.data, self.unsafe, self.valid = G, data, unsafe, valid

    def rho(self, f):
        if self.G.kind == "pt":
            return signal(f, self.data)[:, -1]
        return signal(f, self.data, self.valid)[:, 0]

    def fit(self, f, nprng):
        x0, bounds = self.G.params(f)
        if not x0:
            return (f,) + cost(self.rho(f), self.unsafe)
        x0 = [nprng.uniform(lo, hi) for lo, hi in bounds]
        best = {"c": math.inf, "x": x0}

        def obj(x):
            c, _ = cost(self.rho(self.G.set(f, list(x))[0]), self.unsafe)
            if c < best["c"]:
                best.update(c=c, x=list(x))
            return c
        minimize(obj, x0, method="Powell", bounds=bounds, options={"maxfev": 8 * len(x0), "xtol": 0.1, "ftol": 0.1})
        g = self.G.set(f, best["x"])[0]
        return (g,) + cost(self.rho(g), self.unsafe)

    def mine(self, rng, nprng, max_changes=50, eps=0.05):
        G = self.G
        cur, cc, cm = self.fit(G.random(rng, MAX_LEN), nprng)
        best, bc, bm = cur, cc, cm
        T, ch = 10000.0, 0
        while not (bc < eps or bm < 0.01) and ch < max_changes:
            n_it, k = min(100, 1e5 / T), 0
            while k < n_it and ch < max_changes:
                k += 1; ch += 1
                path, sub = rng.choice(list(G.subtrees(cur)))
                cand = _replace(cur, path, G.random(rng, MAX_LEN - (size(cur) - size(sub))))
                new, c, m = self.fit(cand, nprng)
                if c <= cc or rng.random() < math.exp(-(c - cc) / T):
                    cur, cc, cm = new, c, m
                if c < bc:
                    best, bc, bm = new, c, m
                if bc < eps or bm < 0.01:
                    break
            T *= 0.8
        return best, bc, bm


def examples(rows, H, protocol, nprng, amin):
    """List of (row, cut, unsafe); cut = number of samples the monitor has seen."""
    crash_cuts = np.array([r["tv"] - H for r in rows if r["unsafe"]])
    ex = []
    for r in rows:
        if protocol == "paper":
            ex.append((r, (r["tv"] if r["unsafe"] else r["n"]) - H, r["unsafe"]))
        elif r["unsafe"]:
            c = r["tv"] - H
            ex += [(r, c - int(j * H / 2), True) for j in range(3) if c - int(j * H / 2) > amin]
        else:
            ok = crash_cuts[crash_cuts <= r["n"]]
            if len(ok):
                ex.append((r, int(nprng.choice(ok)), False))
            ex += [(r, int(nprng.integers(amin, r["n"] + 1)), False) for _ in range(3)]
    return ex


def ranges_of(prefixes):
    allv = np.concatenate(prefixes, axis=1)
    return [(float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1.0)
            for lo, hi in zip(allv.min(1), allv.max(1))]


def norm(X, rg):
    lo = np.array([a for a, _ in rg])[:, None]; hi = np.array([b for _, b in rg])[:, None]
    return (X - lo) / (hi - lo)


def moving_average(X, w):
    if w <= 1:
        return X
    c = np.cumsum(np.concatenate([np.repeat(X[:, :1], w, 1), X], 1), 1)
    return (c[:, w:] - c[:, :-w]) / w


def mine_ensemble(cfg, train, grammar, protocol, seed, log=None):
    """One ensemble = one formula from each of the 10 batches of 200 training runs."""
    H, amax = cfg["H"], cfg["AMAX"]
    tb = (0.5 * H, 6.0 * H)
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    nv = len(cfg["vars"])
    G = Grammar(grammar, nv, amax, tb)
    out = []
    for k in range(N_FORM):
        batch = train[k * BATCH:(k + 1) * BATCH]
        ex = examples(batch, H, protocol, nprng, amin=10)
        prefixes = [r["X"][:, :c] for r, c, _ in ex]
        unsafe = np.array([u for *_, u in ex])
        rg = ranges_of(prefixes)
        if grammar == "pt":
            L = 3 * amax
            data = np.empty((len(ex), nv, L))
            for i, p in enumerate(prefixes):
                q = norm(p, rg)[:, -L:]
                data[i, :, L - q.shape[1]:] = q; data[i, :, :L - q.shape[1]] = q[:, :1]
            valid = None
        else:
            L = max(p.shape[1] for p in prefixes)
            data = np.zeros((len(ex), nv, L)); valid = np.zeros((len(ex), L), bool)
            for i, p in enumerate(prefixes):
                data[i, :, :p.shape[1]] = norm(p, rg); valid[i, :p.shape[1]] = True
        f, c, m = Miner(G, data, unsafe, valid).mine(rng, nprng)
        rec = dict(formula=to_json(f), ranges=rg, cost=c, train_msc=m, text=to_string(f, rg, cfg["vars"]))
        out.append(rec)
        if log:
            log(f"  formula {k}: cost {c:.3f}  {rec['text']}")
    return out


# ====================================================================== running a monitor
def trv_trace(ens, grammar, X, stride=1):
    """TRV sum at prefix lengths ks (1..n). pt: every step in one pass; paper: every `stride` steps."""
    n = X.shape[1]
    if grammar == "pt":
        ks = np.arange(1, n + 1)
        tot = np.zeros(n)
        for rec in ens:
            tot += signal(from_json(rec["formula"]), norm(X, rec["ranges"]))
        return ks, tot
    ks = np.unique(np.r_[np.arange(stride, n + 1, stride), n])
    valid = np.arange(n)[None, :] < ks[:, None]
    tot = np.zeros(len(ks))
    for rec in ens:
        Xn = norm(X, rec["ranges"])
        tot += signal(from_json(rec["formula"]), np.broadcast_to(Xn, (len(ks),) + Xn.shape), valid)[:, 0]
    return ks, np.nan_to_num(tot, nan=0.0)


# ====================================================================== metrics (same as improvements/code/evaluate.py)
def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def auc(pos, neg, wneg=None):
    """P(score_pos < score_neg) (lower = more alarming), ties half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    wneg = np.ones(len(neg)) if wneg is None else np.asarray(wneg, float)
    o = np.argsort(neg); neg, wneg = neg[o], wneg[o]
    cw = np.r_[0, np.cumsum(wneg)]
    lo = np.searchsorted(neg, pos, "left"); hi = np.searchsorted(neg, pos, "right")
    return float(np.mean((cw[-1] - cw[hi] + 0.5 * (cw[hi] - cw[lo])) / cw[-1]))


def _at(o, k):
    ks, t = o
    return t[min(np.searchsorted(ks, k), len(ks) - 1)]


def scores(rows, outs, H):
    """Scores at the judgement points, for threshold choice and AUCs."""
    cc = np.array([r["tv"] - H for r in rows if r["unsafe"]])
    U = [i for i, r in enumerate(rows) if r["unsafe"]]; S = [i for i, r in enumerate(rows) if not r["unsafe"]]
    su = np.array([_at(outs[i], rows[i]["tv"] - H) for i in U])
    fv, fw = [], []
    for i in S:
        Lm = cc[cc <= rows[i]["n"]]
        fv += [_at(outs[i], k) for k in Lm]; fw += [1 / len(Lm)] * len(Lm)
    mp = []
    for i in U:
        ks, t = outs[i]; pre = t[ks <= rows[i]["tv"] - H]
        mp.append(pre.min() if len(pre) else np.inf)
    ms = np.array([outs[i][1].min() for i in S])
    return su, np.array(fv), np.array(fw), np.array(mp), ms


def best_theta(sc):
    su, fv, fw, mp, ms = sc
    cand = np.unique(np.r_[su, fv, mp, ms, 0.0]); cand = cand[np.isfinite(cand)]
    cand = np.unique(np.r_[cand, np.nextafter(cand, np.inf)])
    cnt = lambda v, w: np.r_[0, np.cumsum(w[np.argsort(v)])][np.searchsorted(np.sort(v), cand, "left")]
    tp = cnt(su, np.ones(len(su))); fp = cnt(fv, fw)
    ff = 2 * tp / np.maximum(2 * tp + fp + len(su) - tp, 1e-12)
    tp = cnt(mp, np.ones(len(mp))); fp = cnt(ms, np.ones(len(ms)))
    fo = 2 * tp / np.maximum(2 * tp + fp + len(mp) - tp, 1e-12)
    return float(cand[np.argmax(ff)]), float(cand[np.argmax(fo)])


def metrics(rows, outs, H, dt, th_fair=0.0, th_online=0.0):
    U = [i for i, r in enumerate(rows) if r["unsafe"]]; S = [i for i, r in enumerate(rows) if not r["unsafe"]]
    su, fv, fw, mp, ms = scores(rows, outs, H)
    ss = np.array([_at(outs[i], rows[i]["n"] - H) for i in S])
    tp0 = int((su < 0).sum())
    res = dict(paper_f1=f1(tp0, int((ss < 0).sum()), len(U) - tp0), paper_auc=auc(su, ss))
    tp = int((su < th_fair).sum())
    fpr = float(np.sum(fw * (fv < th_fair)) / len(S))
    res.update(fair_f1=f1(tp, fpr * len(S), len(U) - tp), fair_auc=auc(su, fv, fw), fair_fpr=fpr, fair_recall=tp / len(U))
    first, sust = [], []
    for i in U:
        ks, t = outs[i]; al = t < th_online; tv = rows[i]["tv"]
        first.append(tv - ks[np.argmax(al)] if al.any() else -1)
        if al[-1]:
            off = np.where(~al)[0]; sust.append(tv - ks[off[-1] + 1 if len(off) else 0])
        else:
            sust.append(-1)
    first, sust = np.array(first), np.array(sust)
    anyfa = np.array([(outs[i][1] < th_online).any() for i in S])
    early = int((first >= H).sum())
    res.update(online_f1=f1(early, int(anyfa.sum()), len(U) - early), online_auc=auc(mp, ms),
               caught_h_early=early / len(U), alarm_on_at_crash=float((sust >= 0).mean()),
               safe_any_alarm=float(anyfa.mean()),
               safe_frac_time=float(np.mean([(outs[i][1] < th_online).mean() for i in S])),
               warn_s_median=float(np.median(first[first >= H]) * dt) if (first >= H).any() else 0.0,
               sustained_s_median=float(np.median(sust[sust >= 0]) * dt) if (sust >= 0).any() else 0.0,
               theta_fair=th_fair, theta_online=th_online)
    return res


def alarm_curve(rows, outs, th, nbins):
    """Share of runs with the alarm on, by time-to-end (unsafe: time to violation; safe: time since start)."""
    T = max(r["n"] for r in rows) + 1
    res = {}
    for name, want in (("safe", False), ("unsafe", True)):
        A, N = np.zeros(T), np.zeros(T)
        for r, (ks, t) in zip(rows, outs):
            if r["unsafe"] != want:
                continue
            idx = (r["tv"] - ks) if want else ks
            np.add.at(A, idx, t < th); np.add.at(N, idx, 1)
        res[name] = (A / np.maximum(N, 1)), N
    return res


# ====================================================================== baselines
def gb_features(X, amax):
    """[time, feature]: current value + mean/min/max over the last amax steps (causal)."""
    mn = _causal(X, amax, "min"); mx = _causal(X, amax, "max")
    pad = np.repeat(X[:, :1], amax, axis=1); xp = np.concatenate([pad, X], axis=1)
    c = np.cumsum(np.concatenate([np.zeros((X.shape[0], 1)), xp], 1), 1)
    mean = (c[:, amax + 1:] - c[:, :-amax - 1]) / (amax + 1)
    return np.concatenate([X, mean, mn, mx]).T


def train_gb(cfg, rows, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    nprng = np.random.default_rng(seed)
    Xs, ys = [], []
    for r, c, u in examples(rows, cfg["H"], "online", nprng, amin=10):
        Xs.append(gb_features(r["X"][:, :c], cfg["AMAX"])[-1]); ys.append(u)
    ys = np.array(ys)
    w = np.where(ys, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
    return HistGradientBoostingClassifier(random_state=seed).fit(np.array(Xs), ys, sample_weight=w)


def gb_trace(model, cfg, X):
    p = model.predict_proba(gb_features(X, cfg["AMAX"]))[:, 1]
    return np.arange(1, X.shape[1] + 1), 0.5 - p           # low = alarm (alarm when p > 0.5 at theta 0)


def length_rule(train, test, H):
    """Alarm if the prefix is shorter than X steps (X fitted on train, paper protocol)."""
    cu = np.array([r["tv"] - H for r in train if r["unsafe"]]); cs = np.array([r["n"] - H for r in train if not r["unsafe"]])
    X = max((f1((cu < x).sum(), (cs < x).sum(), (cu >= x).sum()), x) for x in np.unique(np.r_[cu, cs]) + 1)[1]
    tu = np.array([r["tv"] - H for r in test if r["unsafe"]]); ts = np.array([r["n"] - H for r in test if not r["unsafe"]])
    tp = int((tu < X).sum())
    fpr = float(np.mean([(tu[tu <= r["n"]] < X).mean() for r in test if not r["unsafe"]]))
    nS = len(ts)
    return dict(X=int(X), paper_f1=f1(tp, (ts < X).sum(), len(tu) - tp), fair_f1=f1(tp, fpr * nS, len(tu) - tp),
                fair_fpr=fpr, recall=tp / len(tu), always_alarm_f1=f1(len(tu), nS, 0))
