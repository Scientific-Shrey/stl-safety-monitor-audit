"""Item 2 analysis + figures from online_<case>.pkl."""
import json, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DT

OUT = "/mnt/project-files/predictive-monitoring/extensions/"
H = 100
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", gray="#8a8984", ink="#0b0b0b", ink2="#52514e")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["ink2"],
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 2})
NAME = {"lead_follower": "Lead-Follower", "traffic_cones": "Traffic Cones"}


def tot(r, e):
    with np.errstate(invalid="ignore"):
        t = r["rob"][e].sum(0)
    return np.nan_to_num(t, nan=0.0, posinf=np.inf, neginf=-np.inf)


def auc(pos, neg):
    s = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    from scipy.stats import rankdata
    rk = rankdata(s)
    return (rk[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def analyse(cs):
    D = pickle.load(open(f"online_{cs}.pkl", "rb")); dt = DT[cs]
    E = D[0]["rob"].shape[0]
    U = [r for r in D if r["unsafe"]]; S = [r for r in D if not r["unsafe"]]
    cutU = np.array([r["tv"] - H for r in U]); cutS = np.array([r["n"] - H for r in S])
    res = dict(case=cs, dt=dt, n_safe=len(S), n_unsafe=len(U), per_ens=[])
    # length-only baseline (paper protocol)
    Ls = np.r_[cutU, cutS]; lab = np.r_[np.ones(len(U), bool), np.zeros(len(S), bool)]
    best = max((2 * ((Ls < x) & lab).sum() / ((Ls < x).sum() + lab.sum()), int(x)) for x in np.unique(Ls) + 1)
    res["length_only"] = dict(f1=best[0], threshold_steps=best[1], auc=auc(-cutU.astype(float), -cutS.astype(float)))
    roc_off, roc_on = [], []
    thetas = np.r_[-np.inf, np.linspace(-60, 60, 241), np.inf] if cs == "traffic_cones" else np.r_[-np.inf, np.linspace(-200, 200, 401), np.inf]
    for e in range(E):
        T = {id(r): tot(r, e) for r in D}
        # paper protocol at the cut point
        su = np.array([T[id(r)][r["ks"] == r["tv"] - H][0] for r in U])
        ss = np.array([T[id(r)][r["ks"] == r["n"] - H][0] for r in S])
        tp, fp = (su < 0).sum(), (ss < 0).sum()
        f1_paper = 2 * tp / (2 * tp + fp + (len(U) - tp))
        # online
        first = []
        for r in U:
            al = T[id(r)] < 0
            first.append(r["tv"] - r["ks"][np.argmax(al)] if al.any() else -1)
        first = np.array(first)
        sust = []   # alarm continuously on from this many steps before the crash
        for r in U:
            al = T[id(r)] < 0
            if not al[-1]:
                sust.append(-1); continue
            off = np.where(~al)[0]
            j = off[-1] + 1 if len(off) else 0
            sust.append(r["tv"] - r["ks"][j])
        sust = np.array(sust)
        fa = np.array([(T[id(r)] < 0).any() for r in S])
        fa_first = np.array([r["ks"][np.argmax(T[id(r)] < 0)] for r in S if (T[id(r)] < 0).any()])
        frac = np.array([(T[id(r)] < 0).mean() for r in S])
        # length-matched: safe runs judged at every unsafe cut length they reach
        fpm = []
        for r in S:
            ks, t = r["ks"], T[id(r)]
            Lm = cutU[cutU <= r["n"]]
            idx = np.searchsorted(ks, Lm)
            fpm.append((t[idx] < 0).mean())
        fpr_m = float(np.mean(fpm))
        fp_m = fpr_m * len(S)
        f1_matched = 2 * tp / (2 * tp + fp_m + (len(U) - tp))
        res["per_ens"].append(dict(
            paper=dict(tp=int(tp), fp=int(fp), f1=f1_paper, auc=auc(-su, -ss)),
            online=dict(caught=int((first >= 0).sum()), caught_h_early=int((first >= H).sum()),
                        lead_s_median=float(np.median(first[first >= 0]) * dt) if (first >= 0).any() else None,
                        lead_steps=first.tolist(), sustained_steps=sust.tolist(),
                        sustained_s_median=float(np.median(sust[sust >= 0]) * dt) if (sust >= 0).any() else None,
                        alarm_on_at_crash=int((sust >= 0).sum()),
                        safe_any_alarm=int(fa.sum()), safe_first_alarm_s_median=float(np.median(fa_first) * dt) if len(fa_first) else None,
                        safe_frac_time_alarmed=float(frac.mean())),
            matched=dict(fpr=fpr_m, f1=f1_matched)))
        roc_off.append([((su < th).mean(), (ss < th).mean()) for th in thetas])
        roc_on.append([(np.mean([(T[id(r)][r["ks"] <= r["tv"] - H] < th).any() for r in U]),
                        np.mean([(T[id(r)] < th).any() for r in S])) for th in thetas])
    res["roc_offline"] = np.array(roc_off).tolist(); res["roc_online"] = np.array(roc_on).tolist()
    # alarm rate over time (avg over ensembles)
    n_max = max(r["n"] for r in D)
    rate = {}
    for name, grp in (("safe", S), ("unsafe", U)):
        A = np.zeros(n_max + 1); N = np.zeros(n_max + 1)
        for r in grp:
            for e in range(E):
                t = tot(r, e); A[r["ks"]] += t < 0; N[r["ks"]] += 1
        rate[name] = (A / np.maximum(N, 1)).tolist(); rate[name + "_n"] = N.tolist()
    res["alarm_rate"] = rate
    res["cut_unsafe"] = cutU.tolist(); res["cut_safe"] = cutS.tolist()
    return res


def summarize(res):
    pe = res["per_ens"]
    m = lambda f: (float(np.mean([f(p) for p in pe])), float(np.std([f(p) for p in pe])))
    return dict(
        paper_f1=m(lambda p: p["paper"]["f1"]), paper_auc=m(lambda p: p["paper"]["auc"]),
        length_only=res["length_only"],
        matched_fpr=m(lambda p: p["matched"]["fpr"]), matched_f1=m(lambda p: p["matched"]["f1"]),
        paper_fpr=m(lambda p: p["paper"]["fp"] / res["n_safe"]),
        online_caught=m(lambda p: p["online"]["caught"] / res["n_unsafe"]),
        online_caught_h_early=m(lambda p: p["online"]["caught_h_early"] / res["n_unsafe"]),
        online_lead_s_median=m(lambda p: p["online"]["lead_s_median"] or 0),
        online_safe_any_alarm=m(lambda p: p["online"]["safe_any_alarm"] / res["n_safe"]),
        online_safe_first_alarm_s=m(lambda p: p["online"]["safe_first_alarm_s_median"] or np.nan),
        online_sustained_s_median=m(lambda p: p["online"]["sustained_s_median"] or 0),
        online_alarm_on_at_crash=m(lambda p: p["online"]["alarm_on_at_crash"] / res["n_unsafe"]),
        online_safe_frac_time=m(lambda p: p["online"]["safe_frac_time_alarmed"]))


if __name__ == "__main__":
    for cs in sys.argv[1:]:
        res = analyse(cs)
        pickle.dump(res, open(f"analysis_{cs}.pkl", "wb"))
        s = summarize(res)
        json.dump(s, open(OUT + f"warning_time_summary_{cs}.json", "w"), indent=1)
        print(cs, json.dumps(s, indent=1))
