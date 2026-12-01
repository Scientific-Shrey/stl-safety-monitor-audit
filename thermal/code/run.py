"""Run the whole pipeline on one of our systems.

python run.py <battery|acc> [--ens E] [--procs P]
Writes out/<system>/{data_summary,formulas_*,eval}.json
"""
import argparse, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stlmon as M
import systems

VARIANTS = {               # name: (grammar, training protocol, moving-average window)
    "paper": ("paper", "paper", 1),          # the paper's method as published
    "paper_online": ("paper", "online", 1),  # ablation: paper grammar, our training examples
    "pt_online": ("pt", "online", 1),        # ours: past-time grammar + length-matched + "stay quiet" cuts
    "pt_online_ma5": ("pt", "online", 5),    # ours + 5-step causal moving average on the sensors
    "pt_online_ttc": ("pt", "online", 1),    # ACC only: ours + a derived time-to-collision signal
}
SYSTEM_ONLY = {"pt_online_ttc": "acc"}


def add_ttc(X):
    """Append time-to-collision = radar range / closing speed (capped at 30 s)."""
    return np.vstack([X, np.minimum(X[0] / np.maximum(-X[1], 1e-3), 30.0)])


def feat(variant, X):
    return add_ttc(X) if variant == "pt_online_ttc" else X


def cfg_for(system, variant):
    cfg = dict(systems.SYSTEMS[system][0])
    if variant == "pt_online_ttc":
        cfg["vars"] = cfg["vars"] + ["ttc"]
    return cfg
SEEDS = [112488, 985088, 546601, 896940, 636390, 849677, 457172, 704427, 465296, 541041]


def get_data(system, out):
    p = out / "data.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    rows = systems.generate(system, 2900, 1)
    train, test = rows[:2000], rows[2000:2600]
    pickle.dump((train, test), open(p, "wb"))
    return train, test


def with_ma(rows, w):
    return rows if w <= 1 else [dict(r, X=M.moving_average(r["X"], w)) for r in rows]


def job(args):
    system, variant, e = args
    cfg = cfg_for(system, variant)
    out = Path(__file__).parent / "out" / system
    f = out / f"formulas_{variant}_{e}.json"
    if f.exists():
        return
    train, _ = pickle.load(open(out / "data.pkl", "rb"))
    g, prot, ma = VARIANTS[variant]
    t0 = time.time()
    ens = M.mine_ensemble(cfg, [dict(r, X=feat(variant, r["X"])) for r in with_ma(train, ma)], g, prot, SEEDS[e])
    f.write_text(json.dumps(dict(variant=variant, ens=e, seconds=time.time() - t0, formulas=ens), indent=1))
    print(system, variant, e, f"{time.time() - t0:.0f}s", flush=True)


def noisy(rows, cfg, level, seed, std):
    rng = np.random.default_rng(seed)
    out = [dict(r, X=r["X"] + rng.normal(0, 1, r["X"].shape) * std[:, None] * level) for r in rows]
    if cfg["name"] == "battery":                       # derived signal is recomputed from the noisy readings
        for r in out:
            r["X"][6] = r["X"][1] - r["X"][4]
    return out


def evaluate(system, n_ens, name):
    """Evaluate one method (a VARIANTS key or "gb"); writes out/<system>/part_<name>.json."""
    cfg = systems.SYSTEMS[system][0]
    out = Path(__file__).parent / "out" / system
    train, test = pickle.load(open(out / "data.pkl", "rb"))
    H, dt = cfg["H"], cfg["dt"]
    std = np.concatenate([r["X"] for r in train], 1).std(1)
    stride = 5 if system == "battery" else 2
    curves, formulas = {}, []
    if name == "gb":
        # boosted-tree reference: fit on training runs 0-999, thresholds on 1000-1999
        models = [M.train_gb(cfg, train[:1000], seed=s) for s in range(3)]
        calib = train[1000::2]
        fns = [(lambda m: (lambda X: M.gb_trace(m, cfg, X)))(m) for m in models]
    else:
        g, prot, ma = VARIANTS[name]
        calib = train[::2]                             # thresholds are chosen on training runs only
        fns = []
        for e in range(n_ens):
            d = json.loads((out / f"formulas_{name}_{e}.json").read_text())
            formulas.append([x["text"] for x in d["formulas"]])
            fns.append((lambda ens_: (lambda X: M.trv_trace(ens_, g, feat(name, M.moving_average(X, ma)), stride)))(d["formulas"]))
    per = []
    for e, fn in enumerate(fns):
        th_fair, th_on = M.best_theta(M.scores(calib, [fn(r["X"]) for r in calib], H))
        rr = {}
        for lvl in (0.0, 0.2, 0.5, 1.0):
            rows = test if lvl == 0 else noisy(test, cfg, lvl, 7, std)
            outs = [fn(r["X"]) for r in rows]
            rr[f"noise{lvl}"] = dict(theta0=M.metrics(rows, outs, H, dt), tuned=M.metrics(rows, outs, H, dt, th_fair, th_on))
            if lvl == 0 and e == 0:
                for key, th in ((name, th_on), (name + "_theta0", 0.0)):
                    c = M.alarm_curve(rows, outs, th, 0)
                    curves[key] = {k: [v[0].round(4).tolist(), v[1].tolist()] for k, v in c.items()}
        per.append(rr)
        print(system, name, e, "online F1 %.3f AUC %.3f FA %.2f | fair F1 %.3f | paper F1 %.3f" % (
            rr["noise0.0"]["tuned"]["online_f1"], rr["noise0.0"]["tuned"]["online_auc"], rr["noise0.0"]["tuned"]["safe_any_alarm"],
            rr["noise0.0"]["tuned"]["fair_f1"], rr["noise0.0"]["theta0"]["paper_f1"]), flush=True)
    (out / f"part_{name}.json").write_text(json.dumps(dict(results=per, formulas=formulas, curves=curves)))


def merge(system):
    out = Path(__file__).parent / "out" / system
    train, test = pickle.load(open(out / "data.pkl", "rb"))
    res, formulas, curves = dict(length_rule=M.length_rule(train, test, systems.SYSTEMS[system][0]["H"])), {}, {}
    for name in [v for v in VARIANTS if SYSTEM_ONLY.get(v, system) == system] + ["gb"]:
        d = json.loads((out / f"part_{name}.json").read_text())
        res[name] = d["results"]; curves.update(d["curves"])
        if d["formulas"]:
            formulas[name] = d["formulas"]
    (out / "eval.json").write_text(json.dumps(dict(results=res, formulas=formulas), indent=1))
    (out / "curves.json").write_text(json.dumps(curves))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("system"); ap.add_argument("--ens", type=int, default=5); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default=None); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    out = Path(__file__).parent / "out" / a.system; out.mkdir(parents=True, exist_ok=True)
    train, test = get_data(a.system, out)
    print(a.system, "train", len(train), "unsafe", sum(r["unsafe"] for r in train), "test", len(test),
          "unsafe", sum(r["unsafe"] for r in test), flush=True)
    if not a.eval:
        jobs = [(a.system, v, e) for v in VARIANTS for e in range(a.ens)
                if a.only in (None, v) and SYSTEM_ONLY.get(v, a.system) == a.system]
        with Pool(a.procs) as p:
            p.map(job, jobs, chunksize=1)
    else:
        names = [a.only] if a.only else [v for v in VARIANTS if SYSTEM_ONLY.get(v, a.system) == a.system] + ["gb"]
        with Pool(a.procs) as p:
            p.starmap(evaluate, [(a.system, a.ens, n) for n in names], chunksize=1)
        merge(a.system)
