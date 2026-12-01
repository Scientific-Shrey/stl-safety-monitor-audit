import json
import numpy as np
import matplotlib.pyplot as plt
from figs_online import C, NAME, OUT

def curve(cs, mode, w, key):
    d = json.load(open(f"noise_{cs}_{mode}_w{w}.json"))
    lv = sorted({r["level"] for r in d["results"]})
    m, s = [], []
    for l in lv:
        v = [e[key] if key == "AV" else e[key]["f1"] for r in d["results"] if r["level"] == l for e in r["ens"]]
        m.append(np.mean(v)); s.append(np.std(v))
    return np.array(lv), np.array(m), np.array(s)

def table():
    rows = {}
    for cs in NAME:
        for mode, w in (("perception", 1), ("all", 1), ("all", 5)):
            try:
                for k in ("AV", "MV", "TRV", "LRV"):
                    lv, m, s = curve(cs, mode, w, k)
                    rows[f"{cs}/{mode}/w{w}/{k}"] = dict(zip(map(str, lv), np.round(m, 3).tolist()))
            except FileNotFoundError:
                pass
    json.dump(rows, open(OUT + "noise_summary.json", "w"), indent=1)
    return rows

if __name__ == "__main__":
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    series = [("AV", "Single formula (avg)", C["gray"]), ("MV", "Majority vote", C["aqua"]),
              ("LRV", "LRV", C["yellow"]), ("TRV", "TRV", C["blue"])]
    for ax, cs in zip(axs, NAME):
        for k, lab, col in series:
            lv, m, s = curve(cs, "all", 1, k)
            xs = np.arange(len(lv))
            ax.plot(xs, m, color=col, marker="o", ms=5, label=lab)
        try:
            lv, m, s = curve(cs, "all", 5, "TRV")
            ax.plot(xs, m, color=C["blue"], ls="--", lw=1.5, label="TRV + 5-step moving average")
        except FileNotFoundError:
            pass
        ax.set_xticks(xs, [f"{l:g}" for l in lv])
        ax.set_xlabel("Noise level (σ, in units of each signal's spread)")
        ax.set_title(NAME[cs], fontsize=11, loc="left")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("F1 (mean of 10 ensembles × 3 seeds)")
    axs[1].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("F1 under Gaussian noise on every observable signal the formulas read (paper protocol)", x=0.06, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT + "fig_noise_f1.png", dpi=200)
    print(json.dumps(table(), indent=0)[:3000])
