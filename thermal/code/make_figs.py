"""Figures + summary table for the battery and ACC studies. python make_figs.py <outdir>"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import systems

HERE = Path(__file__).parent
DST = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figs"; DST.mkdir(parents=True, exist_ok=True)
SYS = ["battery", "acc"]
TITLE = {"battery": "Battery thermal", "acc": "ACC car-following"}
NAMES = {"paper": "Paper's method", "paper_online": "Paper grammar,\nour training", "pt_online": "Ours (past-time)",
         "pt_online_ma5": "Ours + moving avg", "pt_online_ttc": "Ours + TTC\nsignal", "gb": "Boosted trees\n(black box)"}
METHODS = list(NAMES)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

E = {s: json.loads((HERE / "out" / s / "eval.json").read_text()) for s in SYS}
C = {s: json.loads((HERE / "out" / s / "curves.json").read_text()) for s in SYS}
X = {s: json.loads((HERE / "out" / s / "extras.json").read_text()) for s in SYS}
MS = {s: [m for m in METHODS if m in E[s]["results"]] for s in SYS}


def ms(s, m, key, mode="tuned", noise="noise0.0"):
    v = np.array([p[noise][mode][key] for p in E[s]["results"][m]], float)
    return v.mean(), v.std()


# ---------------------------------------------------------------- summary table
table = {}
for s in SYS:
    cfg = systems.SYSTEMS[s][0]
    tr, te = pickle.load(open(HERE / "out" / s / "data.pkl", "rb"))
    rows = {}
    for m in MS[s]:
        r = {k: ms(s, m, k) for k in ("fair_f1", "fair_auc", "online_f1", "online_auc", "safe_any_alarm", "caught_h_early",
                                      "alarm_on_at_crash", "warn_s_median", "sustained_s_median", "safe_frac_time")}
        r["paper_f1"] = ms(s, m, "paper_f1", "theta0"); r["paper_auc"] = ms(s, m, "paper_auc", "theta0")
        r["online_f1_theta0"] = ms(s, m, "online_f1", "theta0"); r["safe_any_alarm_theta0"] = ms(s, m, "safe_any_alarm", "theta0")
        for lvl in ("noise0.2", "noise0.5", "noise1.0"):
            r["online_f1_" + lvl] = ms(s, m, "online_f1", noise=lvl); r["online_auc_" + lvl] = ms(s, m, "online_auc", noise=lvl)
            r["safe_any_alarm_" + lvl] = ms(s, m, "safe_any_alarm", noise=lvl)
        rows[m] = r
    table[s] = dict(methods=rows, references=X[s], length_rule=E[s]["results"]["length_rule"],
                    n=dict(train=len(tr), train_unsafe=sum(r["unsafe"] for r in tr), test=len(te), test_unsafe=sum(r["unsafe"] for r in te)),
                    H_s=cfg["H"] * cfg["dt"], formulas=E[s]["formulas"])
(DST / "summary_table.json").write_text(json.dumps(table, indent=1))

# ---------------------------------------------------------------- example runs
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for i, s in enumerate(SYS):
    cfg = systems.SYSTEMS[s][0]
    tr, _ = pickle.load(open(HERE / "out" / s / "data.pkl", "rb"))
    pick = [next(r for r in tr if r["unsafe"] and r["tv"] > 300), next(r for r in tr if not r["unsafe"])]
    for r, c in zip(pick, ("C3", "C0")):
        t = np.arange(r["n"]) * cfg["dt"]
        lab = "unsafe run" if r["unsafe"] else "safe run"
        ax[i].plot(t, r["truth"], c, lw=2, label=f"{lab}: hidden {cfg['truth_name']}")
        ax[i].plot(t, r["X"][0], c, lw=1, ls=":", label=f"{lab}: {cfg['vars'][0]} sensor")
        if r["unsafe"]:
            ax[i].axvline(t[-1], color=c, lw=.8); ax[i].axvspan(t[-1] - cfg["H"] * cfg["dt"], t[-1], color=c, alpha=.1)
    ax[i].axhline(cfg["limit"], color="k", ls="--", lw=1)
    ax[i].set_xlabel("time (s)"); ax[i].set_title(TITLE[s]); ax[i].legend(fontsize=7.5, loc="best")
ax[1].set_ylim(0, 80)
fig.suptitle("The monitor sees only sensors; the safety rule is on a hidden state. Runs stop at the violation (shaded: last H before it)", fontsize=10)
plt.tight_layout(); plt.savefig(DST / "fig_example_runs.png", dpi=200); plt.close()

# ---------------------------------------------------------------- length shortcut
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for i, s in enumerate(SYS):
    cfg = systems.SYSTEMS[s][0]; _, te = pickle.load(open(HERE / "out" / s / "data.pkl", "rb"))
    H, dt = cfg["H"], cfg["dt"]
    u = [(r["tv"] - H) * dt for r in te if r["unsafe"]]; sf = [(r["n"] - H) * dt for r in te if not r["unsafe"]]
    bins = np.linspace(0, cfg["T"] * dt, 40)
    ax[i].hist(sf, bins, color="C0", alpha=.7, label=f"safe runs ({len(sf)}): all judged at the same, late time")
    ax[i].hist(u, bins, color="C3", alpha=.7, label=f"unsafe runs ({len(u)}): judged H before the violation")
    lr = E[s]["results"]["length_rule"]
    ax[i].set_title(f"{TITLE[s]}: 'prefix shorter than {lr['X'] * dt:.0f} s' rule scores F1 {lr['paper_f1']:.2f}\non the paper's test, using no sensor at all", fontsize=9.5)
    ax[i].set_yscale("log"); ax[i].set_xlabel("prefix length the monitor sees (s)"); ax[i].set_ylabel("runs (log scale)"); ax[i].legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(DST / "fig_length_shortcut.png", dpi=200); plt.close()

# ---------------------------------------------------------------- headline F1
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for i, s in enumerate(SYS):
    x = np.arange(len(MS[s])); w = 0.26
    for j, (key, mode, lab, col) in enumerate([("paper_f1", "theta0", "paper's test", "#bbbbbb"),
                                               ("fair_f1", "tuned", "fair offline test", "#6a9fd4"),
                                               ("online_f1", "tuned", "step by step (online)", "#d4553b")]):
        v = [ms(s, m, key, mode) for m in MS[s]]
        ax[i].bar(x + (j - 1) * w, [a for a, _ in v], w, yerr=[b for _, b in v], color=col, label=lab, capsize=2)
    lr = E[s]["results"]["length_rule"]
    ax[i].axhline(lr["paper_f1"], color="k", ls=":", lw=1); ax[i].text(len(MS[s]) - .5, lr["paper_f1"] - .045, "length-only rule (paper's test)", ha="right", fontsize=7.5)
    ax[i].set_xticks(x, [NAMES[m] for m in MS[s]], fontsize=7.5); ax[i].set_ylim(0, 1.22); ax[i].set_yticks(np.arange(0, 1.01, .2))
    ax[i].set_ylabel("F1 (unsafe class)"); ax[i].set_title(TITLE[s]); ax[i].legend(fontsize=8, loc="upper left", ncol=3, frameon=False)
plt.tight_layout(); plt.savefig(DST / "fig_headline_f1.png", dpi=200); plt.close()

# ---------------------------------------------------------------- alarm over time
fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True)
for i, s in enumerate(SYS):
    cfg = systems.SYSTEMS[s][0]; dt = cfg["dt"]
    for j, (m, key, lab) in enumerate([("paper", "paper_theta0", "Paper's method (alarm when TRV < 0)"),
                                       ("pt_online", "pt_online", "Ours (threshold chosen on training runs)")]):
        c = C[s][key]; a = ax[j, i]
        for k, col, l in (("unsafe", "C3", "unsafe runs, x = seconds before the violation"), ("safe", "C0", "safe runs, x = seconds since start")):
            v, n = np.array(c[k][0]), np.array(c[k][1]); ok = n >= 5
            t = np.arange(len(v))[ok] * dt
            a.plot(-t if k == "unsafe" else t, v[ok], col, label=l)
        a.axvline(-cfg["H"] * dt, color="C3", ls=":", lw=1)
        a.set_title(f"{TITLE[s]}: {lab}", fontsize=9.5); a.set_ylim(0, 1.02); a.legend(fontsize=7.5)
        if i == 0:
            a.set_ylabel("share of runs with alarm on")
        a.set_xlabel("time (s)")
plt.tight_layout(); plt.savefig(DST / "fig_alarm_over_time.png", dpi=200); plt.close()

# ---------------------------------------------------------------- noise
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
lv = [0.0, 0.2, 0.5, 1.0]
for i, s in enumerate(SYS):
    for m, col in zip(["paper", "pt_online", "pt_online_ma5", "pt_online_ttc", "gb"], ["#888888", "C3", "C1", "C4", "C2"]):
        if m not in MS[s]:
            continue
        v = [ms(s, m, "online_auc", noise=f"noise{l}")[0] for l in lv]
        f = [ms(s, m, "online_f1", noise=f"noise{l}")[0] for l in lv]
        ax[i].plot(lv, v, "o-", color=col, label=NAMES[m].replace("\n", " "))
        ax[i].plot(lv, f, "s--", color=col, alpha=.6)
    ax[i].set_xlabel("sensor noise σ (× signal spread), test runs only"); ax[i].set_ylim(0, 1)
    ax[i].set_title(f"{TITLE[s]}: step-by-step monitoring under noise\nsolid = online AUC, dashed = online F1", fontsize=10)
    ax[i].legend(fontsize=7, ncol=2, loc="lower left", frameon=False)
plt.tight_layout(); plt.savefig(DST / "fig_noise.png", dpi=200); plt.close()
print("ok")
