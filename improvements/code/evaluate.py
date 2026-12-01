"""Evaluate a set of ensembles on the 400 test runs of one scenario, offline and step by step.

For every test run we compute the TRV sum (sum of the 10 formulas' robustness;
alarm when < 0) at every prefix length k the monitor could see:
  * past-time ("pt") formulas: one pass over the run gives the value at every k;
  * paper-grammar formulas: evaluated on trace[:, :k] for k on a grid (every step
    in TC, every 10 steps in LF) plus every length the fair test needs.
Crash runs are monitored up to the crash, safe runs over their whole length.

Metrics (per ensemble, then mean +- sd):
  paper   : the paper's protocol (crash runs at tv-h, safe runs at n-h)
  fair    : crash runs at tv-h; each safe run judged at every crash-run judgement
            length it reaches, false-alarm rate averaged (= extension's "length-matched")
  online  : crashes caught >= h steps early, alarm still on at the crash, sustained
            warning time, safe runs with any false alarm, share of safe time alarmed,
            and an online F1 that counts a crash as caught only if the first alarm
            comes >= h early and counts every safe run with any alarm as a false positive.

Usage: python evaluate.py <case> <method> [--noise LEVEL --seed S] [--ma W]
  method = shipped | <variant dir under results/<case>/>
Writes eval/<case>/<method>[_noise..][_ma..].json
"""
import argparse, json, pickle, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "/mnt/project-files/predictive-monitoring/reproduction")
import ptstl, stl  # noqa
from common import H, VARS, DT, REPO  # noqa
from prep import preprocess, signal_std  # noqa
from mine_fair import CACHE, norm  # noqa

RES = {"lead_follower": "lead-follower", "traffic_cones": "traffic-cones"}
STRIDE = {"lead_follower": 10, "traffic_cones": 1}


def load_method(cs, method):
    """List of ensembles; each ensemble = list of (kind, formula, ranges or None)."""
    if method == "shipped":
        d = REPO / "RESULTS" / RES[cs] / "original"
        dirs = sorted([x for x in d.iterdir() if (x / "testing.text").exists()], key=lambda x: int(x.name.split("_")[0]))
        out = []
        for ed in dirs:
            txt = (ed / "testing.text").read_text().split("### Average results")[0]
            out.append([("paper", stl.parse(f.strip()), None) for f in re.findall(r"Formula:\s*\n\s*(.+)", txt)])
        return out
    out = []
    for p in sorted((HERE.parent / "results" / cs / method).glob("ensemble_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        d = json.loads(p.read_text())
        ens = []
        for r in d["formulas"]:
            if isinstance(r["formula"], list):
                ens.append(("pt", ptstl.from_json(r["formula"]), r["ranges"]))
            else:
                ens.append(("paper", stl.parse(r["formula"]), r["ranges"]))
        out.append(ens)
    return out


ENS = None; CS = None; CRASH_CUTS = None


def run_trace(r):
    tr = r["trace"]
    end = r["tv"] if r["unsafe"] else r["n"]
    if ENS[0][0][0] == "pt":
        ks = np.arange(1, end + 1)
        tot = np.zeros((len(ENS), len(ks)))
        for e, ens in enumerate(ENS):
            for _, f, rg in ens:
                X = norm(tr[VARS[CS]], [rg[v] for v in VARS[CS]])
                tot[e] += ptstl.signal(f, X)[ks - 1]
        return ks, tot
    ks = set(range(STRIDE[CS], end + 1, STRIDE[CS])) | {end}
    ks |= {r["tv"] - H} if r["unsafe"] else ({r["n"] - H} | set(int(c) for c in CRASH_CUTS if c <= r["n"]))
    ks = np.array(sorted(k for k in ks if k >= 1))
    tot = np.zeros((len(ENS), len(ks)))
    cache = {}
    for e, ens in enumerate(ENS):
        for _, f, rg in ens:
            key = id(rg)
            if key not in cache:
                cache[key] = tr.astype(np.float64) if rg is None else norm(tr, rg)
            X = cache[key]
            vals = np.array([stl.robustness(f, X[:, :k]) for k in ks])
            with np.errstate(invalid="ignore"):
                tot[e] += vals
    return ks, np.nan_to_num(tot, nan=0.0, posinf=np.inf, neginf=-np.inf)


def _init(ens, cs, cc):
    global ENS, CS, CRASH_CUTS
    ENS, CS, CRASH_CUTS = ens, cs, cc


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def auc(pos, neg, wneg=None):
    """P(score_pos < score_neg) (lower TRV = more alarming), ties count half; optional weights on negatives."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    wneg = np.ones(len(neg)) if wneg is None else np.asarray(wneg, float)
    o = np.argsort(neg); neg, wneg = neg[o], wneg[o]
    cw = np.r_[0, np.cumsum(wneg)]
    lo = np.searchsorted(neg, pos, "left"); hi = np.searchsorted(neg, pos, "right")
    gt = cw[-1] - cw[hi]; eq = cw[hi] - cw[lo]
    return float(np.mean((gt + 0.5 * eq) / cw[-1]))


def scores(rows, out, crash_cuts, e):
    """Per-ensemble scores needed for threshold choice: crash runs at tv-h, safe runs at matched
    lengths (with weights), min TRV before tv-h on crash runs, min TRV over safe runs."""
    U = [i for i, r in enumerate(rows) if r["unsafe"]]; S = [i for i, r in enumerate(rows) if not r["unsafe"]]
    at = lambda i, k: out[i][1][e][np.searchsorted(out[i][0], k)]
    su = np.array([at(i, rows[i]["tv"] - H) for i in U])
    fv, fw = [], []
    for i in S:
        Lm = crash_cuts[crash_cuts <= rows[i]["n"]]
        fv += list(out[i][1][e][np.searchsorted(out[i][0], Lm)]); fw += [1 / len(Lm)] * len(Lm)
    mp = []
    for i in U:
        ks, t = out[i][0], out[i][1][e]
        pre = t[ks <= rows[i]["tv"] - H]
        mp.append(pre.min() if len(pre) else np.inf)
    ms = np.array([out[i][1][e].min() for i in S])
    return su, np.array(fv), np.array(fw), np.array(mp), ms


def _counts(vals, w, cand):
    """Weighted count of vals < t for every t in cand (sorted)."""
    o = np.argsort(vals); v, cw = vals[o], np.r_[0, np.cumsum(w[o])]
    return cw[np.searchsorted(v, cand, "left")]


def best_theta(su, fv, fw, mp, ms):
    """Thresholds maximising (a) fair offline F1 and (b) online F1 on the given (training) runs."""
    cand = np.unique(np.r_[su, fv, mp, ms, 0.0])
    cand = cand[np.isfinite(cand)]
    cand = np.unique(np.r_[cand, np.nextafter(cand, np.inf)])
    tp = _counts(su, np.ones(len(su)), cand); fp = _counts(fv, fw, cand)
    ff = 2 * tp / np.maximum(2 * tp + fp + (len(su) - tp), 1e-12)
    tp = _counts(mp, np.ones(len(mp)), cand); fp = _counts(ms, np.ones(len(ms)), cand)
    fo = 2 * tp / np.maximum(2 * tp + fp + (len(mp) - tp), 1e-12)
    return float(cand[np.argmax(ff)]), float(cand[np.argmax(fo)])


def metrics(rows, out, crash_cuts, dt, thetas=None):
    """thetas: per ensemble alarm threshold (alarm when TRV < theta); default 0 (the paper's rule)."""
    U = [i for i, r in enumerate(rows) if r["unsafe"]]; S = [i for i, r in enumerate(rows) if not r["unsafe"]]
    E = out[0][1].shape[0]
    per = []
    for e in range(E):
        th = 0.0 if thetas is None else thetas[e]
        at = lambda i, k: out[i][1][e][np.searchsorted(out[i][0], k)] - th
        su = np.array([at(i, rows[i]["tv"] - H) for i in U])
        ss = np.array([at(i, rows[i]["n"] - H) for i in S])
        tp = int((su < 0).sum())
        paper = dict(tp=tp, fp=int((ss < 0).sum()), f1=f1(tp, (ss < 0).sum(), len(U) - tp))
        # fair: each safe run at every crash-run cut it reaches
        fpr_runs, fair_vals, fair_w = [], [], []
        for i in S:
            Lm = crash_cuts[crash_cuts <= rows[i]["n"]]
            v = out[i][1][e][np.searchsorted(out[i][0], Lm)] - th
            fpr_runs.append((v < 0).mean()); fair_vals += list(v); fair_w += [1 / len(Lm)] * len(Lm)
        fpr = float(np.mean(fpr_runs))
        fair = dict(fpr=fpr, recall=tp / len(U), f1=f1(tp, fpr * len(S), len(U) - tp), auc=auc(su, fair_vals, fair_w))
        # online
        first, sust, minpre = [], [], []
        for i in U:
            ks, t = out[i][0], out[i][1][e] - th
            al = t < 0
            first.append(rows[i]["tv"] - ks[np.argmax(al)] if al.any() else -1)
            if al[-1]:
                off = np.where(~al)[0]
                sust.append(rows[i]["tv"] - ks[off[-1] + 1 if len(off) else 0])
            else:
                sust.append(-1)
            pre = t[ks <= rows[i]["tv"] - H]
            minpre.append(float(pre.min()) if len(pre) else np.inf)
        first, sust = np.array(first), np.array(sust)
        anyfa = np.array([(out[i][1][e] < th).any() for i in S])
        frac = np.array([(out[i][1][e] < th).mean() for i in S])
        minsafe = [float(out[i][1][e].min() - th) for i in S]
        firstfa = [out[i][0][np.argmax(out[i][1][e] < th)] * dt for i in S if (out[i][1][e] < th).any()]
        early = int((first >= H).sum())
        online = dict(caught_any=float((first >= 0).mean()), caught_h_early=early / len(U),
                      alarm_on_at_crash=float((sust >= 0).mean()),
                      sustained_s_median=float(np.median(sust[sust >= 0]) * dt) if (sust >= 0).any() else 0.0,
                      lead_s_median=float(np.median(first[first >= 0]) * dt) if (first >= 0).any() else 0.0,
                      safe_any_alarm=float(anyfa.mean()), safe_frac_time=float(frac.mean()),
                      safe_first_alarm_s_median=float(np.median(firstfa)) if firstfa else None,
                      f1=f1(early, int(anyfa.sum()), len(U) - early),
                      min_pre_unsafe=minpre, min_safe=minsafe)
        online["auc"] = auc(minpre, minsafe)
        per.append(dict(theta=th, paper=paper, fair=fair, online=online,
                        fair_scores=dict(unsafe=[float(x) for x in su - 0], safe=[float(x) for x in fair_vals])))
    return per


def alarm_rate(rows, out, thetas):
    """Share of (run, ensemble) pairs with the alarm on at each step, safe vs crash runs."""
    n = max(r["n"] for r in rows) + 1
    res = {}
    for name, want in (("safe", False), ("unsafe", True)):
        A, N = np.zeros(n), np.zeros(n)
        for i, r in enumerate(rows):
            if r["unsafe"] != want:
                continue
            ks, t = out[i]
            for e in range(t.shape[0]):
                A[ks] += t[e] < (0.0 if thetas is None else thetas[e]); N[ks] += 1
        res[name] = (A / np.maximum(N, 1)).round(4).tolist(); res[name + "_n"] = N.tolist()
    return res


def summary(per):
    def ms(get):
        v = np.array([get(p) for p in per], float)
        return [float(np.nanmean(v)), float(np.nanstd(v))]
    keys = dict(paper_f1=lambda p: p["paper"]["f1"], paper_fpr=lambda p: p["paper"]["fp"],
                fair_f1=lambda p: p["fair"]["f1"], fair_fpr=lambda p: p["fair"]["fpr"], fair_recall=lambda p: p["fair"]["recall"],
                fair_auc=lambda p: p["fair"]["auc"])
    for k in ("caught_any", "caught_h_early", "alarm_on_at_crash", "sustained_s_median", "lead_s_median",
              "safe_any_alarm", "safe_frac_time", "f1", "auc"):
        keys["online_" + k] = (lambda k: lambda p: p["online"][k])(k)
    return {k: ms(g) for k, g in keys.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("method")
    ap.add_argument("--noise", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ma", type=int, default=1); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--calib-sub", type=int, default=1, help="use every n-th training run for threshold choice")
    a = ap.parse_args()
    cs = a.case
    data = pickle.load(open(CACHE[cs], "rb"))
    rows, train = data["test"], data["train"][::a.calib_sub]
    if a.ma > 1:
        train = [dict(r, trace=preprocess(cs, r["trace"], ma_w=a.ma)) for r in train]
    if a.noise > 0 or a.ma > 1:
        std = signal_std(cs, rows)
        rng = np.random.default_rng(a.seed)
        rows = [dict(r, trace=preprocess(cs, r["trace"], std, a.noise, a.ma, rng)) for r in rows]
    crash_cuts = np.array(sorted(r["tv"] - H for r in rows if r["unsafe"]))
    if a.method.startswith("gb"):
        import gb
        # fit on the first 1000 training runs, choose thresholds on the other 1000 (trees overfit in-sample)
        full = sorted(data["train"], key=lambda r: int(r["id"].split("/")[-1]))
        if a.ma > 1:
            full = [dict(r, trace=preprocess(cs, r["trace"], ma_w=a.ma)) for r in full]
        fit_rows, train = full[:1000], full[1000:][::a.calib_sub]
        models = [gb.train(cs, fit_rows, seed=sd) for sd in range(3)]
        tcc = np.array(sorted(r["tv"] - H for r in train if r["unsafe"]))
        out = [(lambda o: (o[0][0], np.concatenate([x[1] for x in o])))([gb.run(cs, m, r) for m in models]) for r in rows]
        tout = [(lambda o: (o[0][0], np.concatenate([x[1] for x in o])))([gb.run(cs, m, r) for m in models]) for r in train]
        ens = models
    else:
        ens = load_method(cs, a.method)
    if not a.method.startswith("gb"):
      with Pool(a.procs, initializer=_init, initargs=(ens, cs, crash_cuts)) as p:
        out = p.map(run_trace, rows, chunksize=2)
        tcc = np.array(sorted(r["tv"] - H for r in train if r["unsafe"]))
        p.close(); p.join()
      # thresholds chosen on the (clean) training runs, never on the test runs
      with Pool(a.procs, initializer=_init, initargs=(ens, cs, tcc)) as p:
        tout = p.map(run_trace, train, chunksize=4)
    th = [best_theta(*scores(train, tout, tcc, e)) for e in range(len(ens))]
    per = {"theta0": metrics(rows, out, crash_cuts, DT[cs]),
           "theta_fair": metrics(rows, out, crash_cuts, DT[cs], [t[0] for t in th]),
           "theta_online": metrics(rows, out, crash_cuts, DT[cs], [t[1] for t in th])}
    tag = a.method + (f"_noise{a.noise}_s{a.seed}" if a.noise else "") + (f"_ma{a.ma}" if a.ma > 1 else "")
    od = HERE.parent / "eval" / cs; od.mkdir(parents=True, exist_ok=True)
    s = {k: summary(v) for k, v in per.items()}
    rates = {"theta0": alarm_rate(rows, out, None), "theta_online": alarm_rate(rows, out, [t[1] for t in th])}
    (od / f"{tag}.json").write_text(json.dumps(dict(case=cs, method=a.method, noise=a.noise, seed=a.seed, ma=a.ma,
                                                    n_ens=len(ens), thetas=th, summary=s, per_ensemble=per, alarm_rate=rates)))
    for k in s:
        print(cs, tag, k, " ".join(f"{m}={v[0]:.3f}" for m, v in s[k].items()))
