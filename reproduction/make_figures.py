"""Figures + summary tables from reevaluate.py and evaluate_remined.py outputs.

Usage: python make_figures.py <reeval/results.json> <eval_tc.json> <eval_lf.json> <out-dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = json.loads(Path(sys.argv[1]).read_text())
REM = {"traffic_cones": json.loads(Path(sys.argv[2]).read_text()),
       "lead_follower": json.loads(Path(sys.argv[3]).read_text())}
OUT = Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True)

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"AV": "#2a78d6", "MV": "#eb6834", "TRV": "#1baf7a", "LRV": "#eda100"}
NAME = {"lead_follower": "Lead-Follower", "traffic_cones": "Traffic Cones"}
METHODS = ["AV", "MV", "TRV", "LRV"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def f1s(rows, m):
    return np.array([r[m]["f1"] for r in rows])


def ms(x):
    return f"{np.mean(x):.2f} ± {np.std(x):.2f}"


# ---- Figure 1: F1 per ensemble method, shipped formulas vs our re-mined formulas ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, cs in zip(axes, ["lead_follower", "traffic_cones"]):
    groups = [("Authors' formulas\n(re-evaluated)", R[f"{cs}/original"]), ("Our re-mined\nformulas", REM[cs])]
    for gi, (label, rows) in enumerate(groups):
        for mi, m in enumerate(METHODS):
            x = gi * 5 + mi
            v = f1s(rows, m)
            ax.boxplot([v], positions=[x], widths=0.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=COL[m] + "55", edgecolor=COL[m], linewidth=1.5),
                       medianprops=dict(color=COL[m], linewidth=2), whiskerprops=dict(color=COL[m]),
                       capprops=dict(color=COL[m]))
            jit = np.random.default_rng(mi).uniform(-0.15, 0.15, len(v))
            ax.scatter(x + jit, v, s=14, color=COL[m], edgecolor=SURF, linewidth=0.6, zorder=3)
    ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8]); ax.set_xticklabels(METHODS * 2)
    for gi, (label, rows) in enumerate(groups):
        ax.text(gi * 5 + 1.5, -0.2, label + f" (n={len(rows)})", ha="center", va="top", transform=ax.get_xaxis_transform(),
                color=INK2, fontsize=10)
    ax.set_title(NAME[cs], loc="left", fontweight="bold")
    ax.set_ylim(0, 1.02)
axes[0].set_ylabel("F1 on 400 test runs (unsafe = positive)")
fig.tight_layout(); fig.subplots_adjust(bottom=0.25)
fig.savefig(OUT / "fig1_rq2_ensembles.png", dpi=180); plt.close(fig)

# ---- Figure 2: RQ3 sensitivity (TRV F1), from the authors' shipped formulas ----
rq3 = {
    "Prediction horizon h (steps)": {"lead_follower": [("50", "horizon_50"), ("100", "original"), ("150", "horizon_150")],
                                     "traffic_cones": [("50", "horizon_50"), ("100", "original"), ("150", "horizon_150")]},
    "Unsafe share in training (%)": {"lead_follower": [("5", "imbalance_5"), ("10", "imbalance_10"), ("15", "original")],
                                     "traffic_cones": [("2.5", "imbalance_2.5"), ("5", "original"), ("10", "imbalance_10")]},
    "Training runs": {"lead_follower": [("500", "size_50"), ("1000", "size_100"), ("1500", "size_150"), ("2000", "original")],
                      "traffic_cones": [("500", "size_50"), ("1000", "size_100"), ("1500", "size_150"), ("2000", "original")]},
}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
cs_col = {"lead_follower": "#2a78d6", "traffic_cones": "#eb6834"}
for ax, (title, spec) in zip(axes, rq3.items()):
    for cs, pts in spec.items():
        means = [np.mean(f1s(R[f"{cs}/{k}"], "TRV")) for _, k in pts]
        sds = [np.std(f1s(R[f"{cs}/{k}"], "TRV")) for _, k in pts]
        xs = np.arange(len(pts)) if title != "Unsafe share in training (%)" else [float(l) for l, _ in pts]
        # error bars clipped to the valid F1 range [0, 1]
        yerr = [np.minimum(sds, means), np.minimum(sds, 1 - np.array(means))]
        ax.errorbar(xs, means, yerr=yerr, color=cs_col[cs], marker="o", ms=7, lw=2, capsize=3, label=NAME[cs],
                    markeredgecolor=SURF)
        if title != "Unsafe share in training (%)":
            ax.set_xticks(range(len(pts))); ax.set_xticklabels([l for l, _ in pts])
    ax.set_xlabel(title); ax.set_ylim(0, 1.03)
axes[0].set_ylabel("TRV F1 (mean ± sd, 10 ensembles,\nbars clipped to [0, 1])")
axes[0].legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "fig2_rq3_sensitivity.png", dpi=180); plt.close(fig)

# ---- Figure 3: how much the voting implementation details matter ----
fig, ax = plt.subplots(figsize=(7.5, 3.8))
labels, a, b = [], [], []
for cs in ["lead_follower", "traffic_cones"]:
    rows = R[f"{cs}/original"]
    labels += [f"{NAME[cs]}\nMV", f"{NAME[cs]}\nTRV"]
    a += [np.mean(f1s(rows, "MV")), np.mean(f1s(rows, "TRV"))]
    b += [np.mean(f1s(rows, "MV_strict")), np.mean(f1s(rows, "TRV_nan_neutral"))]
x = np.arange(len(labels))
ax.bar(x - 0.19, a, 0.36, color="#2a78d6", label="As coded by the authors")
ax.bar(x + 0.19, b, 0.36, color="#eb6834", label="Consistent rule (ties / NaN no alarm)")
for xi, (u, v) in enumerate(zip(a, b)):
    ax.text(xi - 0.19, u + 0.02, f"{u:.2f}", ha="center", color=INK2, fontsize=9)
    ax.text(xi + 0.19, v + 0.02, f"{v:.2f}", ha="center", color=INK2, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.05); ax.set_ylabel("Mean F1")
ax.legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig3_voting_details.png", dpi=180); plt.close(fig)

# ---- Tables ----
lines = ["## Table A. RQ2: shipped formulas re-evaluated (mean ± sd over 10 ensembles)", "",
         "| Case | Metric | AV | MV | TRV | LRV |", "|---|---|---|---|---|---|"]
for cs in ["lead_follower", "traffic_cones"]:
    rows = R[f"{cs}/original"]
    for met in ["f1", "precision", "recall"]:
        lines.append(f"| {NAME[cs]} | {met} | " + " | ".join(ms([r[m][met] for r in rows]) for m in METHODS) + " |")
lines += ["", "## Table B. Our re-mined ensembles (mean ± sd)", "",
          "| Case | n ensembles | AV F1 | MV F1 | TRV F1 | LRV F1 | TRV precision | TRV recall | minutes per ensemble |",
          "|---|---|---|---|---|---|---|---|---|"]
for cs in ["lead_follower", "traffic_cones"]:
    rows = REM[cs]
    lines.append(f"| {NAME[cs]} | {len(rows)} | " + " | ".join(ms(f1s(rows, m)) for m in METHODS)
                 + f" | {ms([r['TRV']['precision'] for r in rows])} | {ms([r['TRV']['recall'] for r in rows])}"
                 + f" | {np.mean([r['seconds'] for r in rows]) / 60:.1f} |")
lines += ["", "Same, restricted to the 10 ensembles that use the authors' seeds:", "",
          "| Case | AV F1 | MV F1 | TRV F1 | LRV F1 |", "|---|---|---|---|---|"]
for cs in ["lead_follower", "traffic_cones"]:
    rows = [r for r in REM[cs] if r["ensemble"] <= 10]
    lines.append(f"| {NAME[cs]} | " + " | ".join(ms(f1s(rows, m)) for m in METHODS) + " |")
lines += ["", "## Table C. RQ3 (shipped formulas re-evaluated), TRV F1 mean ± sd", "",
          "| Case | Setting | TRV F1 | MV F1 | AV F1 |", "|---|---|---|---|---|"]
for title, spec in rq3.items():
    for cs, pts in spec.items():
        for l, k in pts:
            rows = R[f"{cs}/{k}"]
            lines.append(f"| {NAME[cs]} | {title} = {l} | {ms(f1s(rows, 'TRV'))} | {ms(f1s(rows, 'MV'))} | {ms(f1s(rows, 'AV'))} |")
lines += ["", "## Table D. Voting implementation details (shipped formulas, main setting)", "",
          "| Case | MV as coded | MV strict majority | TRV as coded | TRV with NaN = no alarm |", "|---|---|---|---|---|"]
for cs in ["lead_follower", "traffic_cones"]:
    rows = R[f"{cs}/original"]
    lines.append(f"| {NAME[cs]} | {ms(f1s(rows, 'MV'))} | {ms(f1s(rows, 'MV_strict'))} | {ms(f1s(rows, 'TRV'))} | {ms(f1s(rows, 'TRV_nan_neutral'))} |")
(OUT / "tables.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
