"""Slide figures + tables for the improvement experiments (reads ../eval/)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DT, NAME

ROOT = Path(__file__).parent.parent
EV = ROOT / "eval"
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", gray="#8a8984", ink="#0b0b0b",
         ink2="#52514e", lblue="#9cc3ef", purple="#8a5cc7")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["ink2"],
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "figure.facecolor": "white",
                     "axes.facecolor": "white", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "axes.axisbelow": True, "savefig.dpi": 200})
METHODS = [("shipped", "Paper's shipped monitors", C["orange"]),
           ("paper_matched", "Paper grammar, length-matched data", C["yellow"]),
           ("pt_matched", "Past-time grammar, length-matched data", C["lblue"]),
           ("pt_online", "Ours: past-time + online-aware training", C["blue"]),
           ("gb", "Black-box reference (boosted trees)", C["gray"])]
CASES = ["lead_follower", "traffic_cones"]


def load(cs, tag):
    p = EV / cs / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def headline():
    base = json.loads((EV / "baselines.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    groups = [("Paper's test", "theta0", "paper_f1"),
              ("Fair offline test\n(length-matched)", "theta_fair", "fair_f1"),
              ("Step by step\n(online)", "theta_online", "online_f1")]
    w = 0.14
    for ax, cs in zip(axes, CASES):
        b = base[cs]
        for gi, (gname, th, key) in enumerate(groups):
            # length-only rule
            if key != "online_f1":
                v = b["paper_f1"] if key == "paper_f1" else b["fair_f1"]
                ax.bar(gi - 2.5 * w, v, w, color="white", edgecolor=C["ink2"], hatch="///", label="Length-only rule" if gi == 0 else None)
            else:
                ax.text(gi - 2.5 * w, 0.02, "n/a", ha="center", fontsize=8, color=C["ink2"], rotation=90)
            for mi, (m, lab, col) in enumerate(METHODS):
                d = load(cs, m)
                if d is None:
                    continue
                mu, sd = d["summary"][th][key]
                ax.bar(gi + (mi - 1.5) * w, mu, w, yerr=sd, color=col, ecolor=C["ink2"], capsize=2, error_kw=dict(lw=0.8),
                       label=lab if gi == 0 else None)
        ax.axhline(b["always_alarm_f1"], ls="--", color=C["ink"], lw=1)
        ax.text(2.45, b["always_alarm_f1"] + 0.015, "alarm on every run", ha="right", fontsize=8.5, color=C["ink"])
        ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=10)
        ax.set_title(NAME[cs], fontsize=13, loc="left"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("F1 (crash = positive)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(ROOT / "fig_headline_f1.png", bbox_inches="tight"); plt.close(fig)


def roc_curve(per, kind):
    """Mean ROC over ensembles. kind=online: crashes flagged >= h early vs safe runs with any alarm.
    kind=fair: crash runs at tv-h vs safe runs at matched lengths."""
    grid = np.linspace(0, 1, 101)
    ys = []
    for p in per:
        if kind == "online":
            pos, neg = np.array(p["online"]["min_pre_unsafe"]), np.array(p["online"]["min_safe"])
        else:
            pos, neg = np.array(p["fair_scores"]["unsafe"]), np.array(p["fair_scores"]["safe"])
        th = np.unique(np.r_[pos, neg, np.inf]); th = th[~np.isnan(th)]
        tpr = np.array([(pos < t).mean() for t in th] + [1.0]); fpr = np.array([(neg < t).mean() for t in th] + [1.0])
        o = np.lexsort((tpr, fpr)); fpr, tpr = np.r_[0, fpr[o]], np.r_[0, tpr[o]]
        ys.append(np.interp(grid, fpr, np.maximum.accumulate(tpr)))
    return grid, np.mean(ys, 0)


def rocs():
    for kind, title, xl, yl in (("online", "Step-by-step monitoring", "Safe runs with at least one false alarm",
                                 "Crashes flagged ≥ h steps ahead"),
                                ("fair", "Fair offline test", "False-alarm rate (safe runs at crash-run lengths)",
                                 "Crashes flagged h steps ahead")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for ax, cs in zip(axes, CASES):
            for m, lab, col in METHODS:
                d = load(cs, m)
                if d is None:
                    continue
                x, y = roc_curve(d["per_ensemble"]["theta0"], kind)
                a = d["summary"]["theta0"]["online_auc" if kind == "online" else "fair_auc"][0]
                ax.plot(x, y, color=col, label=f"{lab} (AUC {a:.2f})", ls="--" if m == "gb" else "-")
            ax.plot([0, 1], [0, 1], color=C["ink2"], lw=1, ls=":")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_xlabel(xl); ax.set_ylabel(yl)
            ax.set_title(NAME[cs], loc="left", fontsize=13); ax.legend(fontsize=8, frameon=False, loc="lower right")
        fig.suptitle(title + " (alarm threshold swept; mean over 10 ensembles)", fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(ROOT / f"fig_roc_{kind}.png", bbox_inches="tight"); plt.close(fig)


def alarm_time():
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True)
    for col, cs in enumerate(CASES):
        for row, (m, th, lab) in enumerate((("shipped", "theta0", "Paper's shipped monitors"),
                                            ("pt_online", "theta_online", "Ours (online-calibrated threshold)"))):
            ax = axes[row, col]; d = load(cs, m)
            if d is None:
                continue
            r = d["alarm_rate"][th]
            for name, color, txt in (("safe", C["blue"], "safe runs"), ("unsafe", C["orange"], "crash runs (until the crash)")):
                y = np.array(r[name]); n = np.array(r[name + "_n"])
                ok = n >= max(5, 0.2 * n.max())
                t = np.arange(len(y)) * DT[cs]
                ax.plot(t[ok], y[ok], color=color, label=txt, lw=1.6)
            ax.set_title(f"{NAME[cs]}: {lab}", loc="left", fontsize=11)
            ax.set_ylim(0, 1); ax.set_xlabel("time into the run (s)" if row == 1 else "")
            if col == 0:
                ax.set_ylabel("share of runs with alarm on")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "fig_alarm_over_time.png", bbox_inches="tight"); plt.close(fig)


def noise():
    levels = [0, 0.2, 0.5, 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, cs in zip(axes, CASES):
        for m, ma, lab, col in (("pt_online", 1, "Ours, raw signals", C["blue"]),
                                ("pt_online_ma5", 5, "Ours + 5-step moving average", C["aqua"])):
            for key, ls, kl in (("online_auc", "-", "step-by-step AUC"), ("fair_auc", "--", "fair offline AUC")):
                ys = []
                for lv in levels:
                    tags = [m + (f"_noise{lv}_s{s}" if lv else "") + (f"_ma{ma}" if ma > 1 else "") for s in ((0, 1) if lv else (0,))]
                    vals = [load(cs, t)["summary"]["theta0"][key][0] for t in tags if load(cs, t)]
                    ys.append(np.mean(vals) if vals else np.nan)
                ax.plot(levels, ys, ls=ls, marker="o", color=col, label=f"{lab}: {kl}")
        ax.axhline(0.5, color=C["ink2"], lw=1, ls=":")
        ax.set_xlabel("sensor noise σ (× each signal's spread)"); ax.set_title(NAME[cs], loc="left", fontsize=13)
        ax.set_ylim(0.4, 1)
    axes[0].set_ylabel("AUC (0.5 = chance)"); axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(ROOT / "fig_noise.png", bbox_inches="tight"); plt.close(fig)


def table():
    rows = []
    for cs in CASES:
        for m, lab, _ in METHODS + [("pt_online_ma5_ma5", "Ours + 5-step moving average", None)]:
            d = load(cs, m)
            if d is None:
                continue
            s = d["summary"]
            rows.append(dict(case=cs, method=m, label=lab, **{f"{th}:{k}": v for th in s for k, v in s[th].items()}))
    (EV / "summary_table.json").write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    which = sys.argv[1:] or ["headline", "rocs", "alarm_time", "noise", "table"]
    for w in which:
        globals()[w]()
    print("ok")
