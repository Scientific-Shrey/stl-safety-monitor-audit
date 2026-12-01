"""Figures + summary table for the ACC + lane-keeping case study (reads ../eval/)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa
from data import H, load  # noqa

ROOT = Path(__file__).parent.parent
EV = ROOT / "eval"
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", violet="#6250d6", gray="#8a8984",
         ink="#0b0b0b", ink2="#52514e")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["ink2"],
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "figure.facecolor": "white",
                     "axes.facecolor": "white", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "axes.axisbelow": True, "savefig.dpi": 200})
METHODS = [("paper", "Paper's method (paper protocol)", C["orange"]),
           ("paper_matched", "Paper grammar, length-matched data", C["yellow"]),
           ("pt_online", "Ours: past-time + online-aware", C["blue"]),
           ("pt_online_ma5", "Ours + 5-step moving average", C["aqua"]),
           ("gb", "Boosted trees (not interpretable)", C["violet"])]


def ev(tag):
    if tag == "pt_online_ma5":
        tag += "_ma5"                 # evaluated with --ma 5
    p = EV / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fig_example():
    d = load()["test"]
    safe = next(r for r in d if not r["unsafe"] and r["info"]["kind"] == "brake")
    gap = next(r for r in d if r["unsafe"] and r["info"]["cause"] == "gap" and r["tv"] > 150)
    lane = next(r for r in d if r["unsafe"] and r["info"]["cause"] == "lane" and r["tv"] > 150)
    t = np.arange(sim.N) * sim.DT
    fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
    for j, (r, title) in enumerate(((safe, "Safe run (lead brakes)"), (gap, f"Gap violation ({gap['info']['kind']})"),
                                    (lane, f"Lane departure ({lane['info']['kind']})"))):
        tr, hd = r["trace"], r["hidden"]
        ax = axes[0, j]
        ax.plot(t, hd[0], color=C["ink"], label="true gap (hidden)")
        ax.plot(t, tr[0], color=C["blue"], lw=1, alpha=0.8, label="radar range (observed)")
        ax.axhline(sim.D_MIN, color=C["orange"], ls="--", lw=1); ax.set_ylim(-5, 160); ax.set_title(title, fontsize=11)
        ax = axes[1, j]
        ax.plot(t, hd[1], color=C["ink"], label="true lateral offset (hidden)")
        ax.plot(t, tr[7], color=C["blue"], lw=1, alpha=0.8, label="camera offset (observed)")
        ax.fill_between(t, -1.2, 1.2, where=tr[9] < 0.5, color=C["gray"], alpha=0.25, lw=0, label="camera lost markings")
        for s in (-1, 1):
            ax.axhline(s * sim.Y_MAX, color=C["orange"], ls="--", lw=1)
        ax.set_ylim(-1.2, 1.2)
        ax = axes[2, j]
        ax.plot(t, tr[2], color=C["ink"], lw=1.5, label="ego speed [m/s]")
        ax.plot(t, 20 * tr[5], color=C["orange"], lw=1, label="brake x20")
        ax.plot(t, 20 * tr[4], color=C["aqua"], lw=1, label="throttle x20")
        ax.set_xlabel("time [s]")
        for a in axes[:, j]:
            if r["unsafe"]:
                a.axvline(r["tv"] * sim.DT, color=C["orange"], lw=1.5)
                a.axvspan((r["tv"] - H) * sim.DT, r["tv"] * sim.DT, color=C["orange"], alpha=0.12, lw=0)
    axes[0, 0].set_ylabel("gap [m]"); axes[1, 0].set_ylabel("lateral offset [m]"); axes[2, 0].set_ylabel("speed / pedals")
    for i in range(3):
        axes[i, 0].legend(fontsize=8, loc="upper left" if i else "upper right")
    fig.suptitle("ACC + lane keeping: what is hidden vs what the monitor sees (orange line = violation, band = last 1.5 s)",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(ROOT / "fig_example_runs.png"); plt.close(fig)


def fig_headline(base):
    keys = [("paper_f1", "Paper protocol F1"), ("fair_f1", "Fair offline F1\n(length-matched)"),
            ("online_f1", "Online F1\n(step by step, ≥1.5 s early)")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    w = 0.14
    for gi, (k, _) in enumerate(keys):
        if k != "online_f1":
            v = base["paper_f1"] if k == "paper_f1" else base["fair_f1"]
            ax.bar(gi - 2.5 * w, v, w, color="white", edgecolor=C["ink2"], hatch="///", label="Length-only rule" if gi == 0 else None)
            ax.text(gi - 2.5 * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=C["ink"])
        else:
            ax.text(gi - 2.5 * w, 0.02, "n/a", ha="center", fontsize=8, color=C["ink2"], rotation=90)
        for mi, (m, lab, col) in enumerate(METHODS):
            e = ev(m)
            if e is None:
                continue
            th = "theta0" if k == "paper_f1" else ("theta_fair" if k == "fair_f1" else "theta_online")
            if m == "paper" and k == "paper_f1":
                th = "theta0"
            mu, sd = e["summary"][th][k]
            ax.bar(gi + (mi - 1.5) * w, mu, w, yerr=sd, color=col, ecolor=C["ink2"], capsize=2, error_kw=dict(lw=0.8),
                   label=lab if gi == 0 else None)
            ax.text(gi + (mi - 1.5) * w, mu + sd + 0.02, f"{mu:.2f}", ha="center", fontsize=8, color=C["ink"])
    ax.axhline(base["always_alarm_f1"], ls="--", color=C["ink"], lw=1)
    ax.text(2.48, base["always_alarm_f1"] + 0.015, "alarm on every run", ha="right", fontsize=8.5, color=C["ink"])
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in keys]); ax.set_ylim(0, 1.12); ax.set_ylabel("F1 (violation = positive)")
    ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax.set_title("ACC + lane keeping, 1000 test runs: mean ± sd over 10 ensembles", fontsize=12)
    fig.tight_layout(); fig.savefig(ROOT / "fig_headline_f1.png"); plt.close(fig)


def fig_alarm_time():
    """Alarm rate vs time-to-violation (violating runs) and share of safe time alarmed."""
    d = load()["test"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m, lab, col in METHODS[1:]:
        e = ev(m)
        if e is None:
            continue
        per = e["per_ensemble"]["theta_online"]
        leads = np.concatenate([np.array(p["online"]["first_alarm_steps"]) for p in per]) * sim.DT
        x = np.linspace(0, 10, 101)
        ax[0].plot(x, [(leads >= v).mean() for v in x], color=col, label=lab)
        short = {"paper_matched": "Paper grammar\n(matched)", "pt_online": "Ours", "pt_online_ma5": "Ours + MA5", "gb": "Boosted\ntrees"}[m]
        ax[1].bar(short,
                  e["summary"]["theta_online"]["online_safe_any_alarm"][0], color=col)
    ax[0].axvline(H * sim.DT, color=C["ink2"], ls=":", lw=1); ax[0].text(H * sim.DT + 0.1, 0.02, "1.5 s", fontsize=9, color=C["ink2"], transform=ax[0].get_xaxis_transform())
    ax[0].set_xlabel("first alarm at least this many seconds before the violation"); ax[0].set_ylabel("share of violating runs")
    ax[0].set_title("Warning time (online thresholds)", fontsize=11); ax[0].legend(fontsize=8.5)
    ax[1].set_ylabel("share of safe 40 s runs with ≥1 false alarm"); ax[1].set_title("False alarms on safe runs", fontsize=11)
    ax[1].tick_params(axis="x", labelsize=8.5); ax[1].set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(ROOT / "fig_warning_time.png"); plt.close(fig)


def fig_by_cause():
    d = load()["test"]
    U = [r for r in d if r["unsafe"]]
    groups = [("gap", "kind", k) for k in ("brake", "cut_in", "stalled")] + [("lane", None, None)]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.25
    for mi, m in enumerate(("pt_online", "pt_online_ma5", "gb")):
        e = ev(m)
        if e is None:
            continue
        col = dict(METHODS_DICT)[m]
        per = e["per_ensemble"]["theta_online"]
        F = np.array([p["online"]["first_alarm_steps"] for p in per])     # [ens, unsafe run]
        vals, labs = [], []
        for cause, key, val in groups:
            idx = [i for i, r in enumerate(U) if r["info"]["cause"] == cause and (key is None or r["info"][key] == val)]
            vals.append((F[:, idx] >= H).mean() if idx else np.nan)
            labs.append(f"{'gap: ' + val if key else 'lane departure'}\n(n={len(idx)})")
        ax.bar(np.arange(len(groups)) + (mi - 1) * w, vals, w, color=col, label=dict((a, b) for a, b, _ in METHODS)[m])
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("caught ≥1.5 s early"); ax.set_ylim(0, 1); ax.legend(fontsize=8.5)
    ax.set_title("Which violations the online monitors catch in time", fontsize=11)
    fig.tight_layout(); fig.savefig(ROOT / "fig_by_cause.png"); plt.close(fig)


def fig_noise():
    levels = [0.0, 0.2, 0.5, 1.0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for m, lab, col, ma in (("pt_online", "Ours, raw signals", C["blue"], 1), ("pt_online_ma5", "Ours + MA5", C["aqua"], 5),
                            ("gb", "Boosted trees", C["violet"], 1), ("paper_matched", "Paper grammar, matched", C["yellow"], 1)):
        for j, (k, th) in enumerate((("fair_f1", "theta_fair"), ("online_f1", "theta_online"))):
            ys = []
            for lv in levels:
                tags = [f"{m}" + (f"_noise{lv}_s{s}" if lv else "") + (f"_ma{ma}" if ma > 1 else "") for s in (0, 1)]
                es = [ev(t) for t in (tags if lv else tags[:1])]
                es = [e for e in es if e]
                ys.append(np.mean([e["summary"][th][k][0] for e in es]) if es else np.nan)
            ax[j].plot(levels, ys, marker="o", color=col, label=lab)
    for j, t in enumerate(("Fair offline F1", "Online F1")):
        ax[j].set_xlabel("sensor noise (σ in units of each signal's std)"); ax[j].set_title(t, fontsize=11); ax[j].set_ylim(0, 1)
    ax[0].legend(fontsize=8.5)
    fig.suptitle("Noise added to the monitor's sensor copy only (monitors trained on clean data)", fontsize=12)
    fig.tight_layout(); fig.savefig(ROOT / "fig_noise.png"); plt.close(fig)


METHODS_DICT = [(m, c) for m, _, c in METHODS]


def table(base):
    rows = []
    for m, lab, _ in METHODS:
        e = ev(m)
        if e is None:
            continue
        s0, sf, so = e["summary"]["theta0"], e["summary"]["theta_fair"], e["summary"]["theta_online"]
        f = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
        rows.append(dict(method=lab, paper_f1=f(s0["paper_f1"]), fair_f1=f(sf["fair_f1"]), fair_auc=f(sf["fair_auc"]),
                         online_f1=f(so["online_f1"]), online_auc=f(so["online_auc"]),
                         caught_early=f(so["online_caught_h_early"]), lead_s=f(so["online_lead_s_median"]),
                         safe_fa=f(so["online_safe_any_alarm"]), safe_time=f(so["online_safe_frac_time"]),
                         theta0_safe_fa=f(s0["online_safe_any_alarm"]), theta0_online_f1=f(s0["online_f1"])))
    (EV / "summary_table.json").write_text(json.dumps(dict(rows=rows, length_only=base), indent=1))
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))


if __name__ == "__main__":
    base = json.loads((EV / "baselines.json").read_text())
    fig_example(); fig_headline(base); fig_alarm_time(); fig_by_cause(); fig_noise(); table(base)
