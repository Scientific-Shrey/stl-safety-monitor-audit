import json, pickle
import numpy as np
import matplotlib.pyplot as plt
from figs_online import C, NAME, OUT
fig, ax = plt.subplots(figsize=(7, 4.4))
groups = [("Paper protocol\n(TRV)", C["blue"]), ("Length only\n(no formula)", C["gray"]), ("Safe runs cut at\ncrash-run lengths (TRV)", C["orange"])]
x = np.arange(2); w = 0.26
for gi, (lab, col) in enumerate(groups):
    vals, errs = [], []
    for cs in ("lead_follower", "traffic_cones"):
        s = json.load(open(OUT + f"warning_time_summary_{cs}.json"))
        v = {0: s["paper_f1"], 1: [s["length_only"]["f1"], 0], 2: s["matched_f1"]}[gi]
        vals.append(v[0]); errs.append(v[1])
    b = ax.bar(x + (gi - 1) * w, vals, w * 0.92, color=col, label=lab.replace("\n", " "), yerr=errs,
               error_kw=dict(ecolor=C["ink2"], lw=1, capsize=3))
    for xi, v, e in zip(x + (gi - 1) * w, vals, errs):
        ax.text(xi, v + e + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=C["ink"])
ax.set_xticks(x, [NAME["lead_follower"], NAME["traffic_cones"]])
ax.set_ylim(0, 1.4); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_ylabel("F1 (crash = positive)")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=9)
ax.set_title("Removing the trace-length shortcut (mean ± sd over 10 ensembles)", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(OUT + "fig_length_shortcut.png", dpi=200)
