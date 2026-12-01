import pickle, sys
import numpy as np
import matplotlib.pyplot as plt
from figs_online import C, NAME, H, OUT

def fig_alarm_rate(res):
    cs, dt = res["case"], res["dt"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, col, lab in (("safe", C["blue"], f"Safe runs (n={res['n_safe']})"), ("unsafe", C["orange"], f"Crash runs (n={res['n_unsafe']})")):
        rate = np.array(res["alarm_rate"][name]); n = np.array(res["alarm_rate"][name + "_n"])
        ok = n >= (0.2 * n.max())
        t = np.arange(len(rate)) * dt
        ax.plot(t[ok], 100 * rate[ok], color=col, label=lab)
    cu = np.array(res["cut_unsafe"]) * dt; csf = np.array(res["cut_safe"]) * dt
    ax.axvspan(cu.min(), cu.max(), color=C["orange"], alpha=0.10, lw=0)
    ax.axvspan(csf.min(), csf.max(), color=C["blue"], alpha=0.10, lw=0)
    ax.text(cu.min() - 0.01 * csf.max(), 104, "paper judges\ncrash runs here", ha="right", va="bottom", fontsize=9, color=C["ink2"])
    ax.text(csf.max() + 0.01 * csf.max(), 104, "paper judges\nsafe runs here", ha="left", va="bottom", fontsize=9, color=C["ink2"])
    ax.set_ylim(0, 125); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time since start of run (s)"); ax.set_ylabel("Runs with TRV alarm on (%)")
    ax.set_title(f"{NAME[cs]}: monitor run step by step (TRV, mean of 10 ensembles)", fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.82))
    fig.tight_layout(); fig.savefig(OUT + f"fig_alarm_over_time_{cs}.png", dpi=200); plt.close(fig)

def fig_lead(res):
    cs, dt = res["case"], res["dt"]
    lead = np.concatenate([np.array(p["online"]["lead_steps"]) for p in res["per_ens"]])
    sust = np.concatenate([np.array(p["online"]["sustained_steps"]) for p in res["per_ens"]])
    caught = lead[lead >= 0] * dt; held = sust[sust >= 0] * dt
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.linspace(0, max(caught.max(), H * dt) * 1.02, 30)
    ax.hist(caught, bins=bins, color=C["orange"], edgecolor="#fcfcfb", linewidth=1.5, alpha=0.35, label="First alarm (any)")
    ax.hist(held, bins=bins, color=C["orange"], edgecolor="#fcfcfb", linewidth=1.5, label="Alarm stays on until the crash")
    ax.legend(frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(1, 0.88))
    ax.axvline(H * dt, color=C["ink"], lw=1.5, ls="--")
    ax.text(H * dt + 0.02 * bins[-1], ax.get_ylim()[1] * 1.0, f"paper's horizon h = {H} steps = {H*dt:.1f} s", va="top", ha="left", fontsize=9, color=C["ink2"], bbox=dict(fc="#fcfcfb", ec="none", pad=1))
    miss = (sust < 0).mean() * 100
    ax.set_xlabel("Time before the crash (s)"); ax.set_ylabel("Crash runs (all 10 ensembles)")
    ax.set_title(f"{NAME[cs]}: warning time before crash (alarm off at crash: {miss:.0f}%)", fontsize=11, loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(OUT + f"fig_warning_time_{cs}.png", dpi=200); plt.close(fig)

def fig_roc(res):
    cs = res["case"]
    off = np.array(res["roc_offline"]).mean(0); on = np.array(res["roc_online"]).mean(0)
    cu = np.array(res["cut_unsafe"]); csf = np.array(res["cut_safe"])
    ths = np.unique(np.r_[cu, csf, 0, 10**6])
    ln = np.array([((cu < t).mean(), (csf < t).mean()) for t in ths])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot(ln[:, 1] * 100, ln[:, 0] * 100, color=C["gray"], ls="--", lw=1.5, label="Trace length only (no formula)")
    ax.plot(off[:, 1] * 100, off[:, 0] * 100, color=C["blue"], label="TRV, paper protocol (one check per run)")
    ax.plot(on[:, 1] * 100, on[:, 0] * 100, color=C["orange"], label="TRV, run step by step")
    pf = np.mean([p["paper"]["fp"] for p in res["per_ens"]]) / res["n_safe"] * 100
    pt = np.mean([p["paper"]["tp"] for p in res["per_ens"]]) / res["n_unsafe"] * 100
    ax.plot([pf], [pt], "o", ms=8, color=C["blue"], mec="#fcfcfb", mew=2, zorder=5)
    ax.annotate("default cutoff\n(sum < 0)", (pf, pt), xytext=(18, -40), textcoords="offset points", fontsize=9, color=C["ink2"],
                arrowprops=dict(arrowstyle="-", color=C["ink2"], lw=0.8))
    ax.set_xlim(-2, 102); ax.set_ylim(-2, 102)
    ax.set_xlabel("Safe runs falsely alarmed (%)"); ax.set_ylabel("Crash runs caught ≥ h steps early (%)")
    ax.set_title(f"{NAME[cs]}: sweeping the TRV alarm cutoff", fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT + f"fig_cutoff_sweep_{cs}.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    for cs in sys.argv[1:]:
        res = pickle.load(open(f"analysis_{cs}.pkl", "rb"))
        fig_alarm_rate(res); fig_lead(res); fig_roc(res)
