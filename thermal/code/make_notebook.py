"""Build the Colab-ready notebook from systems.py + stlmon.py (so the notebook and the scripts never drift)."""
import sys
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
strip = lambda p: (HERE / p).read_text()

cells = [
    md("""# Predictive STL monitors for our own car systems: battery thermal + ACC

CS637 group project, extension of *Mining Specifications for Predictive Safety Monitoring* (Nesterini et al., ICCPS 2025).

We take the pipeline we built for the paper's driving data and apply it to **two car subsystems we simulate ourselves**:

1. **EV battery-pack thermal management.** The monitor never sees the cell *core* temperature. It sees a lagged, noisy surface thermistor, coolant outlet temperature, current, voltage, ambient temperature, the pump command and the coolant rise (outlet minus ambient). Unsafe = core temperature reaches 80 °C, at which point the pack shuts down (the run stops, like a crash run in the paper). Hidden causes: coolant-pump degradation and heavy load segments.
2. **Adaptive cruise control (ACC)** following a lead car or meeting a stopped obstacle (the team's idea). The monitor sees radar range / range-rate, ego speed, IMU acceleration and the brake command. Unsafe = true gap < 1 m (collision, run stops). Hidden: road friction, actuator lag, lead-car hard braking, obstacle reveals.

For each system we:
- check the **run-length shortcut** (unsafe runs stop early, so a "prefix is short" rule can look like a great monitor);
- mine **paper-style monitors** (grammar `G, F, G[a:end], F[a:end]`, the paper's training cuts);
- mine **our length-free monitors** (past-time `H[a]` / `O[a]` over the last few seconds, length-matched training, "stay quiet" cuts from random points of safe runs);
- evaluate them three ways (paper's test, fair offline test, **step by step** with false alarms and warning time in seconds);
- compare with a boosted-tree reference, and run a sensor-noise test.

**Runtime:** with the defaults below (2 ensembles per method) the whole notebook takes about 15–25 min on a free Colab CPU. Our reported numbers use 5 ensembles (`N_ENS = 5`)."""),
    code("!pip -q install scikit-learn scipy matplotlib"),
    md("## 1. The two simulators (`systems.py`)"),
    code(strip("systems.py")),
    md("## 2. The monitor pipeline (`stlmon.py`): grammars, miner, TRV, metrics, baselines"),
    code(strip("stlmon.py")),
    md("## 3. Settings"),
    code("""N_ENS = 2            # ensembles per method (we used 5 for the reported numbers)
SYSTEMS_TO_RUN = ["battery", "acc"]
METHODS = {          # name: (grammar, training protocol, moving-average window)
    "paper": ("paper", "paper", 1),          # the paper's method
    "pt_online": ("pt", "online", 1),        # ours
}
SEEDS = [112488, 985088, 546601, 896940, 636390]
import time, numpy as np, matplotlib.pyplot as plt"""),
    md("## 4. Generate data and look at it\n\n2000 training runs (10 batches of 200, as in the paper) and 600 test runs per system."),
    code("""DATA = {}
for s in SYSTEMS_TO_RUN:
    rows = generate(s, 2900, 1)
    DATA[s] = (rows[:2000], rows[2000:2600])
    tr, te = DATA[s]
    print(s, "train", len(tr), "unsafe", sum(r["unsafe"] for r in tr), "| test", len(te), "unsafe", sum(r["unsafe"] for r in te))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
tr = DATA["battery"][0]
for r, c in [(next(r for r in tr if r["unsafe"]), "C3"), (next(r for r in tr if not r["unsafe"]), "C0")]:
    t = np.arange(r["n"]) * BATTERY["dt"]
    ax[0].plot(t, r["truth"], c, label=("unsafe" if r["unsafe"] else "safe") + ": hidden core temp")
    ax[0].plot(t, r["X"][0], c, ls=":", label="surface sensor (what the monitor sees)")
ax[0].axhline(80, color="k", ls="--"); ax[0].set_xlabel("s"); ax[0].set_ylabel("C"); ax[0].legend(fontsize=8); ax[0].set_title("Battery")
if "acc" in DATA:
    tr = DATA["acc"][0]
    for r, c in [(next(r for r in tr if r["unsafe"]), "C3"), (next(r for r in tr if not r["unsafe"]), "C0")]:
        t = np.arange(r["n"]) * ACC["dt"]
        ax[1].plot(t, r["truth"], c, label=("unsafe" if r["unsafe"] else "safe") + ": true gap")
        ax[1].plot(t, r["X"][0], c, ls=":", alpha=.6, label="radar range")
    ax[1].axhline(1, color="k", ls="--"); ax[1].set_ylim(0, 80); ax[1].set_xlabel("s"); ax[1].legend(fontsize=8); ax[1].set_title("ACC")
plt.tight_layout(); plt.show()"""),
    md("## 5. The run-length shortcut\n\nUnsafe runs stop at the violation. Under the paper's protocol a monitor judges unsafe runs H steps before the violation and safe runs H steps before their end, so *how long the prefix is* already tells the answer. The rule \"alarm if the prefix is shorter than X\" needs no sensor at all."),
    code("""for s in SYSTEMS_TO_RUN:
    cfg = SYSTEMS[s][0]; tr, te = DATA[s]
    print(s, length_rule(tr, te, cfg["H"]))"""),
    md("## 6. Mine the monitors\n\nOne ensemble = 10 formulas, one per batch of 200 training runs. About 1–2 min per ensemble per method on Colab."),
    code("""ENS = {}
for s in SYSTEMS_TO_RUN:
    cfg = SYSTEMS[s][0]; tr, _ = DATA[s]
    for m, (g, prot, ma) in METHODS.items():
        for e in range(N_ENS):
            t0 = time.time()
            ENS[(s, m, e)] = mine_ensemble(cfg, [dict(r, X=moving_average(r["X"], ma)) for r in tr], g, prot, SEEDS[e])
            print(s, m, e, f"{time.time()-t0:.0f}s")
for (s, m, e), ens in ENS.items():
    if e == 0:
        print(f"\\n{s} / {m}, ensemble 0:")
        for x in ens[:4]: print("   ", x["text"])"""),
    md("## 7. Evaluate: paper's test, fair offline test, step by step\n\n- **Paper's test:** unsafe runs judged H steps before the violation, safe runs H steps before their end, alarm when TRV < 0.\n- **Fair test:** each safe run judged at every length at which unsafe runs are judged.\n- **Step by step:** the monitor runs at every step. A violation counts as caught only if the first alarm comes ≥ H steps early; a safe run with *any* alarm is a false alarm. Thresholds are chosen on training runs."),
    code("""def method_fn(s, m, e):
    g, _, ma = METHODS[m]; ens = ENS[(s, m, e)]
    return lambda X: trv_trace(ens, g, moving_average(X, ma), 5 if s == "battery" else 2)

RES = {}
for s in SYSTEMS_TO_RUN:
    cfg = SYSTEMS[s][0]; tr, te = DATA[s]; H, dt = cfg["H"], cfg["dt"]
    calib = tr[::2]
    fns = {m: [method_fn(s, m, e) for e in range(N_ENS)] for m in METHODS}
    gbm = [train_gb(cfg, tr[:1000], seed=0)]
    fns["gb"] = [lambda X, mm=gbm[0]: gb_trace(mm, cfg, X)]
    for m, fl in fns.items():
        rs = []
        for fn in fl:
            cal = tr[1000::2] if m == "gb" else calib
            thf, tho = best_theta(scores(cal, [fn(r["X"]) for r in cal], H))
            outs = [fn(r["X"]) for r in te]
            rs.append((metrics(te, outs, H, dt), metrics(te, outs, H, dt, thf, tho), outs, tho))
        RES[(s, m)] = rs
        mean = lambda k, i=1: np.mean([x[i][k] for x in rs])
        print(f"{s:8s} {m:10s} paper F1 {mean('paper_f1', 0):.2f} | fair F1 {mean('fair_f1'):.2f} | online F1 {mean('online_f1'):.2f}"
              f" AUC {mean('online_auc'):.2f} | safe runs false-alarming {100*mean('safe_any_alarm'):.0f}%"
              f" | caught >= H early {100*mean('caught_h_early'):.0f}% | median warning {mean('warn_s_median'):.1f}s")"""),
    md("## 8. Alarm over time: safe vs unsafe runs"),
    code("""fig, axes = plt.subplots(len(SYSTEMS_TO_RUN), 2, figsize=(12, 3.5 * len(SYSTEMS_TO_RUN)), squeeze=False)
for i, s in enumerate(SYSTEMS_TO_RUN):
    cfg = SYSTEMS[s][0]; _, te = DATA[s]
    for j, (m, th0) in enumerate([("paper", True), ("pt_online", False)]):
        _, _, outs, tho = RES[(s, m)][0]
        c = alarm_curve(te, outs, 0.0 if th0 else tho, 0)
        ax = axes[i, j]
        for k, col in (("safe", "C0"), ("unsafe", "C3")):
            a, n = c[k]; ok = n >= 5; t = np.arange(len(a))[ok] * cfg["dt"]
            ax.plot(-t if k == "unsafe" else t, a[ok], col, label=k + (" (x: s before violation)" if k == "unsafe" else " (x: s since start)"))
        ax.set_ylim(0, 1); ax.set_title(f"{s}: {m}"); ax.set_ylabel("share of runs alarmed"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
    md("## 9. Sensor-noise test\n\nGaussian noise with σ = level × each signal's spread, added to the test runs only; thresholds stay the clean ones."),
    code("""for s in SYSTEMS_TO_RUN:
    cfg = SYSTEMS[s][0]; tr, te = DATA[s]; H, dt = cfg["H"], cfg["dt"]
    std = np.concatenate([r["X"] for r in tr], 1).std(1)
    for lvl in (0.2, 0.5, 1.0):
        rng = np.random.default_rng(7)
        noisy = [dict(r, X=r["X"] + rng.normal(0, 1, r["X"].shape) * std[:, None] * lvl) for r in te]
        if s == "battery":
            for r in noisy: r["X"][6] = r["X"][1] - r["X"][4]     # recompute the derived coolant rise
        for m in METHODS:
            fn = method_fn(s, m, 0); tho = RES[(s, m)][0][3]
            r_ = metrics(noisy, [fn(r["X"]) for r in noisy], H, dt, 0.0, tho)
            print(f"{s:8s} noise {lvl}: {m:10s} online F1 {r_['online_f1']:.2f} AUC {r_['online_auc']:.2f} false-alarm runs {100*r_['safe_any_alarm']:.0f}%")"""),
    md("""## 10. Notes and limitations

- Both simulators are simplified models built for this study, not validated vehicle models; the point is a controllable testbed where the safety state is hidden from the monitor.
- Thresholds are chosen on training runs (each formula's own batch is part of them), as in our improvement study.
- Our full results (5 ensembles, ablations, smoothing, plots) are in `RESULTS.md` next to this notebook."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "colab": {"provenance": []}})
# the .py sources carry a module docstring + __main__-free code, so they paste straight in
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else str(HERE / "thermal_acc_monitors.ipynb"))
print("written")
