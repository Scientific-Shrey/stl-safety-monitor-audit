import nbformat as nbf
from pathlib import Path
CODE = Path("/mnt/project-files/predictive-monitoring/acc-lane/code")
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Predictive Safety Monitoring for Adaptive Cruise Control + Lane Keeping

### A CS637 Embedded Cyber-Physical Systems project: a new case study of our own

**Based on:** *Mining Specifications for Predictive Safety Monitoring*, Nesterini et al., ICCPS 2025.

This notebook applies the paper's idea to a car system we built ourselves: a car that controls its **acceleration** with respect to the vehicle or obstacle in front of it (adaptive cruise control, ACC) and its **position in the lane** (lane keeping, LKA), on a curvy road.

The safety rule is written on the **true** state of the car (the real gap and the real lateral offset). The monitor never sees that state. It only sees noisy sensor signals (radar, camera, speed, pedals, steering), and it must warn **before** the rule is broken.

**How this differs from the paper's Lead-Follower case study.** The paper's Lead-Follower is a Webots car following a lead car with a camera-based controller and a single longitudinal rule. Ours is a separate Python model with our own dynamics: two coupled controllers (ACC and lane keeping), a hidden road friction, a stationary-object radar filter, cut-ins, stalled cars, sensor dropouts, and a two-part rule (gap *and* lane departure). Nothing here is taken from the paper's simulator.

The notebook runs end to end in Google Colab with only NumPy, SciPy, pandas, scikit-learn and matplotlib. By default it runs a **quick** configuration (3 monitor ensembles per method, about 20 to 30 minutes on a standard Colab CPU). Set `FULL = True` to run all 10 ensembles per method, as in our reported results.
""")
code(r"""
FULL = False          # True = 10 ensembles per method (as in RESULTS.md), False = 3 (quick)
N_ENS = 10 if FULL else 3

import os, sys, time, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
os.environ["ACC_CACHE"] = "acc_lane.pkl"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False})
print("numpy", np.__version__)
""")
md(r"""
## 0. Write the project's modules

All the code lives in small Python files so the same code runs here and in our scripts. The next cells write them next to the notebook. They are the exact files in our project folder (`acc-lane/code/`):

| file | what it does |
|---|---|
| `sim.py` | the car, road, sensors and controllers (Section 1) |
| `data.py` | 2000 training runs + 1000 test runs, fixed seeds |
| `stl.py` | robustness of the paper's STL fragment (G, F, G[a:end], F[a:end]) |
| `ptstl.py` | robustness of our past-time grammar (H[a], O[a]) |
| `prep.py` | monitor-side sensor noise and moving average |
| `mine.py` | the paper's miner: simulated annealing + Powell, the authors' cost, 10 batches of 200 runs |
| `evaluate.py` | offline (paper and fair) and step-by-step online evaluation, boosted-tree baseline |
| `voting.py` | AV / MV / TRV / LRV |
""")
for f in ["sim.py", "data.py", "stl.py", "ptstl.py", "prep.py", "mine.py", "evaluate.py", "voting.py"]:
    code(f"%%writefile {f}\n" + (CODE / f).read_text())
code(r"""
import importlib
for m in ["sim", "data", "stl", "ptstl", "prep", "mine", "evaluate", "voting"]:
    if m in sys.modules: importlib.reload(sys.modules[m])
import sim, data, mine, evaluate, voting, ptstl, prep
from data import H
print("modules ready; prediction horizon H =", H, "steps =", H * sim.DT, "s")
""")
md(r"""
## 1. The system

**Longitudinal (ACC).** Time-gap policy on the radar: desired gap $d^* = 4 + T_h v$, command $a = 0.23(d_{radar} - d^*) + 0.74\,\dot d_{radar}$, never above the cruise command, capped at the usual ACC comfort limits $[-3.5, 2]$ m/s². The real deceleration is also limited by the hidden road friction $\mu g$. A first-order actuator lag (0.3 s) sits between command and car.

**Lateral (lane keeping).** Feed-forward on the camera's lane curvature plus feedback on camera lateral offset and heading ($\omega_n = 0.8$ rad/s, $\zeta = 0.9$), steering lag 0.2 s, and the tyres cap the lateral acceleration at $0.9 \mu g$. A curve-speed advisor slows the car when the camera sees a tight curve.

**Hazards (randomised per run):** the lead car brakes (mildly or hard, sometimes to a stop, sometimes stop-and-go), a slower car cuts in, the lead car changes lane and reveals a stalled car (ACC radars ignore stationary objects until they are close), radar dropouts, camera dropouts (the lane keeper then holds its last estimate), curves of 120 to 600 m radius, cross-wind gusts, dry / wet / icy road, and the driver's time-gap setting (1.0 to 2.2 s).

**Hidden safety rule** (on the true state):
$$\varphi_{safe} = G\big(\,gap > 2\text{ m}\ \wedge\ |y_{lateral}| < 0.9\text{ m}\,\big)$$

**What the monitor sees** (10 signals, like the paper's 10): radar range, radar range-rate, ego speed, ego acceleration (IMU), throttle, brake, steering angle, camera lane offset, camera heading, camera confidence.

**Every run lasts 40 s**, whatever happens. The simulation does not stop at the violation.
""")
code(r"""
d = data.load()          # about 30 s the first time; cached afterwards
train, test = d["train"], d["test"]
for name, rows in (("train", train), ("test", test)):
    u = [r for r in rows if r["unsafe"]]
    print(f"{name}: {len(rows)} runs, {len(u)} violate the rule ({len(u)/len(rows):.1%}); "
          f"gap {sum(r['info']['cause']=='gap' for r in u)}, lane {sum(r['info']['cause']=='lane' for r in u)}")
""")
code(r"""
info = pd.DataFrame([r["info"] for r in test])
info["unsafe"] = info["tv"].notna()
display(info.groupby("kind")["unsafe"].agg(["count", "mean"]).rename(columns={"mean": "share unsafe"}))
display(info.groupby("mu")["unsafe"].agg(["count", "mean"]).rename(columns={"mean": "share unsafe"}))
plt.figure(figsize=(7, 3))
plt.hist(info.loc[info.unsafe, "tv"] * sim.DT, bins=40)
plt.xlabel("time of first violation [s]"); plt.ylabel("runs"); plt.title("Violations happen throughout the 40 s")
plt.show()
""")
code(r"""
def show_run(r):
    t = np.arange(sim.N) * sim.DT; tr, hd = r["trace"], r["hidden"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t, hd[0], "k", label="true gap (hidden)"); ax[0].plot(t, tr[0], lw=1, label="radar range (observed)")
    ax[0].axhline(sim.D_MIN, color="r", ls="--"); ax[0].set_ylim(-5, 160); ax[0].legend()
    ax[1].plot(t, hd[1], "k", label="true lateral offset (hidden)"); ax[1].plot(t, tr[7], lw=1, label="camera offset")
    ax[1].fill_between(t, -1.2, 1.2, where=tr[9] < 0.5, color="gray", alpha=.3, label="camera lost markings")
    ax[1].axhline(sim.Y_MAX, color="r", ls="--"); ax[1].axhline(-sim.Y_MAX, color="r", ls="--"); ax[1].legend()
    ax[2].plot(t, tr[2], label="speed"); ax[2].plot(t, 20 * tr[5], label="brake x20"); ax[2].plot(t, 20 * tr[4], label="throttle x20"); ax[2].legend()
    if r["unsafe"]:
        for a in ax: a.axvline(r["tv"] * sim.DT, color="r")
    ax[0].set_title(f"{r['info']['kind']}, mu={r['info']['mu']}, " + (f"violation ({r['info']['cause']}) at {r['tv']*sim.DT:.1f} s" if r["unsafe"] else "safe"))
    ax[2].set_xlabel("time [s]"); plt.tight_layout(); plt.show()

show_run(next(r for r in test if r["unsafe"] and r["info"]["cause"] == "gap" and r["tv"] > 150))
show_run(next(r for r in test if r["unsafe"] and r["info"]["cause"] == "lane" and r["tv"] > 150))
""")
md(r"""
## 2. The prediction task

As in the paper, a violating run is judged **H = 15 steps (1.5 s) before its first violation**. The paper judges a safe run on the prefix that ends H steps before the end of the run.

### Does a fixed run length remove the length shortcut?

In the paper's own data we found that the simulations stop at the crash, so a "the prefix is short" rule scores very well. Here every run lasts 40 s. But under the paper's protocol, a safe run is **always** judged at 38.5 s, and a violating run is judged earlier. So the shortcut is still there, because it comes from the judging protocol and not only from the simulator:
""")
code(r"""
import baselines_inline  # noqa  (written below)
""".replace("import baselines_inline  # noqa  (written below)", r"""
from evaluate import f1, auc
def cuts(rows):
    return (np.array([r["tv"] - H for r in rows if r["unsafe"]]), np.array([r["n"] - H for r in rows if not r["unsafe"]]))
cu, cs = cuts(train)
X = max(((f1((cu < x).sum(), (cs < x).sum(), (cu >= x).sum()), x) for x in np.unique(np.r_[cu, cs]) + 1))[1]
tu, ts = cuts(test); tp = int((tu < X).sum())
print(f"length-only rule 'alarm if the prefix is shorter than {X} steps': paper-protocol F1 = {f1(tp, (ts < X).sum(), len(tu) - tp):.2f}")
fpr = np.mean([(tu < X).mean() for r in test if not r["unsafe"]])
print(f"same rule when safe runs are judged at the violating runs' cut times ('fair'): F1 = {f1(tp, fpr * len(ts), len(tu) - tp):.2f} (= alarm on everything)")
"""))
md(r"""
## 3. The paper's method on our system

We mine with the paper's algorithm and grammar (until-free STL with `G`, `F`, `G[a:end]`, `F[a:end]`, length at most 7, simulated annealing + Powell, the authors' cost function, 10 batches of 200 training runs, one formula per batch, per-batch min-max normalisation). Each ensemble takes about a minute.

Watch the formulas: the miner quickly finds formulas like `eventually[247:end_trace](...)`, which are only true if the prefix is longer than 247 steps. That is the length shortcut, found automatically, with cost close to 0.
""")
code(r"""
RES = {}
def mine_variant(variant, n=N_ENS):
    out = []
    for e in range(n):
        t0 = time.time()
        res = mine.mine_ensemble(train, variant, mine.SEEDS[e], log=lambda *a: None)
        out.append(res)
        print(f"{variant} ensemble {e+1}: {time.time()-t0:.0f} s; first formulas:")
        for f in res["formulas"][:3]:
            print("    ", f["text"])
    RES[variant] = out
    return out

def to_ens(results):
    from evaluate import stl
    ens = []
    for res in results:
        ens.append([("pt", ptstl.from_json(f["formula"]), f["ranges"]) if isinstance(f["formula"], list)
                    else ("paper", stl.parse(f["formula"]), f["ranges"]) for f in res["formulas"]])
    return ens

_ = mine_variant("paper")
""")
md(r"""
### Fix 1: length-matched training data (`paper_matched`)

Each safe training run is cut at a time drawn from the violating runs' cut times, so the prefix length carries no information. The grammar is still the paper's.
""")
code(r"""_ = mine_variant("paper_matched")""")
md(r"""
### Fix 2: our length-free, online-ready monitors (`pt_online`)

This is the improvement from our earlier work on the paper's data, applied unchanged here:
- **past-time bounded grammar**: `H[a] φ` (φ held at every step of the last a steps) and `O[a] φ` (φ held at some step of the last a steps), with a ≤ 3 s. A verdict depends only on the last 3 s, never on absolute time or run length, so the same formula can run step by step in the car.
- **training data**: length-matched cuts, plus 3 "stay quiet here" cuts at random times of every safe run, plus 2 extra positives per violating run (0.75 s and 1.5 s earlier).
- **alarm threshold** on the TRV sum chosen on the training runs (never on test runs).

We also mine the same on 5-step moving-averaged sensors (`pt_online_ma5`) for the noise test.
""")
code(r"""_ = mine_variant("pt_online"); _ = mine_variant("pt_online_ma5")""")
md(r"""
## 4. AV, MV, TRV and LRV (offline)

The paper's four ways to use an ensemble: average single formula (AV), majority vote (MV), total robustness voting (TRV), largest robustness voting (LRV). We score them under the paper's protocol and under the fair, length-matched protocol (each safe run judged at every violating-run cut time).
""")
code(r"""
rows_v = []
for v in RES:
    rv = [dict(r, trace=prep.preprocess(r["trace"], ma_w=5)) for r in test] if v.endswith("_ma5") else test
    per = [voting.ensemble_scores(e, rv) for e in to_ens(RES[v])]
    for m in ("AV", "MV", "TRV", "LRV"):
        rows_v.append(dict(method=v, voting=m, paper_F1=np.mean([p[m]["paper_f1"] for p in per]),
                           fair_F1=np.mean([p[m]["fair_f1"] for p in per])))
voting_df = pd.DataFrame(rows_v).round(3)
display(voting_df.pivot(index="method", columns="voting", values=["paper_F1", "fair_F1"]))
""")
md(r"""
## 5. Step-by-step (online) evaluation

A monitor in a car runs at every step. We run each TRV ensemble over every test run (violating runs up to the violation, safe runs over all 40 s) and measure:
- **caught ≥ 1.5 s early**: share of violations whose first alarm comes at least H steps before;
- **warning time**: median seconds from first alarm to violation;
- **safe runs with any false alarm** in 40 s, and the share of safe time spent alarming;
- **online F1**: a violation counts as caught only if warned ≥ 1.5 s early; every safe run with any alarm counts as a false positive.

`theta0` is the paper's rule (alarm when TRV < 0); `theta_online` is the threshold chosen on training runs for online F1.

The boosted-tree reference (`gb`) uses the same 10 signals and training examples with causal 3 s window features (mean, min, max). It is not interpretable; it shows what these signals can support.
""")
code(r"""
EVAL = {}
for v in RES:
    t0 = time.time()
    EVAL[v], _ = evaluate.evaluate(v, test, train, procs=2, calib_sub=1 if v.startswith("pt") else 4,
                                   ma=5 if v.endswith("_ma5") else 1, ens=to_ens(RES[v]))
    print(v, f"{time.time()-t0:.0f} s")
t0 = time.time(); EVAL["gb"], _ = evaluate.evaluate("gb", test, train); print("gb", f"{time.time()-t0:.0f} s")

def row(v):
    s0, sf, so = (EVAL[v]["summary"][k] for k in ("theta0", "theta_fair", "theta_online"))
    return dict(method=v, paper_F1=s0["paper_f1"][0], fair_F1=sf["fair_f1"][0], fair_AUC=sf["fair_auc"][0],
                online_F1=so["online_f1"][0], caught_1p5s=so["online_caught_h_early"][0], warn_s=so["online_lead_s_median"][0],
                safe_runs_FA=so["online_safe_any_alarm"][0], safe_FA_theta0=s0["online_safe_any_alarm"][0])
summary = pd.DataFrame([row(v) for v in EVAL]).round(3)
display(summary)
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = np.linspace(0, 10, 101)
for v in EVAL:
    if v == "paper": continue
    per = EVAL[v]["per_ensemble"]["theta_online"]
    leads = np.concatenate([np.array(p["online"]["first_alarm_steps"]) for p in per]) * sim.DT
    ax[0].plot(x, [(leads >= q).mean() for q in x], label=v)
    rate = EVAL[v]["alarm_rate"]["theta_online"]
    ax[1].plot(np.arange(len(rate["safe"])) * sim.DT, rate["safe"], label=v)
ax[0].axvline(1.5, ls=":", color="gray"); ax[0].set_xlabel("first alarm at least this many s before the violation")
ax[0].set_ylabel("share of violating runs"); ax[0].legend()
ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("share of safe runs alarming at that step"); ax[1].legend()
plt.tight_layout(); plt.show()
""")
md(r"""
## 6. Sensor noise

We add Gaussian noise (σ = 0.2, 0.5, 1.0 times each signal's standard deviation) to the monitor's copy of the continuous sensors only; the car's controllers are unchanged. Monitors are trained on clean data. The `pt_online_ma5` monitors smooth their inputs with a 5-step moving average.
""")
code(r"""
noise_rows = []
for lv in (0.2, 0.5, 1.0):
    for v, ma in (("pt_online", 1), ("pt_online_ma5", 5), ("gb", 1)):
        e, _ = evaluate.evaluate(v, test, train, noise=lv, seed=0, ma=ma, procs=2, ens=None if v == "gb" else to_ens(RES[v]))
        noise_rows.append(dict(method=v, noise=lv, fair_F1=e["summary"]["theta_fair"]["fair_f1"][0],
                               online_F1=e["summary"]["theta_online"]["online_f1"][0],
                               safe_runs_FA=e["summary"]["theta_online"]["online_safe_any_alarm"][0]))
display(pd.DataFrame(noise_rows).round(3))
""")
md(r"""
## 7. What the monitors look like

One formula from our `pt_online` ensemble, in original units. A formula describes **safe** behaviour: when the TRV sum of the 10 formulas drops below the threshold, the monitor raises an alarm.
""")
code(r"""
for f in RES["pt_online"][0]["formulas"]:
    print(f"len {f['length']}  {f['text']}")
""")
md(r"""
## 8. Takeaways

See `RESULTS.md` in the project folder for the full numbers (10 ensembles per method) and their interpretation. In short:

1. **The length shortcut is a protocol problem, not only a simulator problem.** Even with fixed 40 s runs, the paper's protocol judges safe runs later than violating runs, and the paper's miner finds `eventually[a:end]` formulas that read the prefix length.
2. **Length-free monitors work on a second, independent system.** The same fix we proposed for the paper's case studies (past-time grammar + online-aware training + a calibrated threshold) gives monitors that can run step by step in the car.
3. **Not every violation is predictable from these sensors**; the per-cause breakdown in `RESULTS.md` shows which are.
""")
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                  "colab": {"provenance": []}}
nbf.write(nb, "/mnt/project-files/predictive-monitoring/acc-lane/ACC_LaneKeeping_Predictive_Monitoring.ipynb")
print("ok", len(C))
