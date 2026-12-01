"""Item 3: sensor-noise stress test on the shipped ensembles.
Gaussian noise (sigma = level x that signal's std over the clean test set) is added
to the raw sensor columns before the loader builds derived signals, so difference
features (e.g. change in pixel count over 50 steps) see the noise too. Labels come
from the untouched ground-truth distance. Optional causal moving-average filter
(window w) on the noisy signals as a simple mitigation.
Usage: python noise.py <case> <mode: perception|all> <w>"""
import json, sys, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
from common import *

UNK = loaders.UNKNOWN
COLS = {
    "lead_follower": {"perception": {"black_car_angle", "distance_sensors", "num_pixel_black", "agglomerate_size_1",
                                     "agglomerate_size_2", "yellow_line_angle"},
                      "ego": {"ego_vel_lin", "ego_heading"}},
    "traffic_cones": {"perception": {"estimated_dist_cones", "size_biggest_bb", "size_2_biggest_bb", "conf_biggest_bb",
                                     "pixel_count_color", "biggest_aggl_size", "biggest_2_aggl_size"},
                      "ego": {"current_speed", "steering_angle"}},
}
LEVELS = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
SEEDS = [0, 1, 2]
_read = pd.read_csv


def col_std(cs, cols):
    vals = {c: [] for c in cols}
    for sub, idx in PARTS[cs]:
        folder = REPO / "data" / cs / "final_datasets" / sub
        files = []
        for case in ("pos", "neg"):
            for i in idx:
                p = folder / f"data_supervisor_{case}" / f"traces_{i}.csv"
                if not p.exists():
                    continue
                files.append(p)
                if cs == "lead_follower":
                    files += [folder / "data_follower" / f"black_car_angle_{i}.csv", folder / "data_lead" / f"yellow_line_angle_{i}.csv"]
                else:
                    files.append(folder / "data_gaussian_cnn" / f"traces_{i}.csv")
        for p in files:
            df = _read(p, skipinitialspace=True)
            for c in cols & set(df.columns):
                x = df[c].to_numpy(float)
                vals[c].append(x[np.isfinite(x) & (x != UNK)])
    return {c: float(np.std(np.concatenate(v))) for c, v in vals.items()}


def make_reader(level, seed, std, w):
    def reader(path, *a, **k):
        df = _read(path, *a, skipinitialspace=True, **k)
        rng = np.random.default_rng([seed, zlib.crc32(str(path).encode())])
        for c in set(std) & set(df.columns):
            x = df[c].to_numpy(float).copy()
            ok = np.isfinite(x) & (x != UNK)
            x[ok] += rng.normal(0, level * std[c], ok.sum())
            if w > 1:
                s = pd.Series(np.where(ok, x, np.nan)).rolling(w, min_periods=1).mean().to_numpy()
                x[ok] = s[ok]
            df[c] = x
        return df
    return reader


def metrics(alarm, unsafe):
    tp = int((alarm & unsafe).sum()); fp = int((alarm & ~unsafe).sum()); fn = int((~alarm & unsafe).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(f1=2 * p * r / (p + r) if p + r else 0.0, precision=p, recall=r, tp=tp, fp=fp, fn=fn)


def run(args):
    cs, cols, level, seed, std, w = args
    loaders.pd.read_csv = make_reader(level, seed, {c: std[c] for c in cols}, w)
    safe, unsafe = [], []
    for sub, idx in PARTS[cs]:
        s, u = loaders.collect(cs, REPO / "data" / cs / "final_datasets" / sub, idx, 100)
        safe += [t for _, t in s]; unsafe += [t for _, t in u]
    traces = safe + unsafe
    lab = np.array([False] * len(safe) + [True] * len(unsafe))
    out = []
    for forms in ensembles(cs):
        rob = np.array([[stl.robustness(n, t) for t in traces] for n in forms])
        with np.errstate(invalid="ignore"):
            tot = rob.sum(0)
        largest = rob[np.argmax(np.abs(rob), 0), np.arange(rob.shape[1])]
        single = [metrics(r < 0, lab)["f1"] for r in rob]
        out.append(dict(AV=float(np.mean(single)), MV=metrics((rob < 0).sum(0) > len(forms) / 2, lab),
                        TRV=metrics(tot < 0, lab), LRV=metrics(largest < 0, lab)))
    return dict(case=cs, level=level, seed=seed, w=w, n_unsafe=int(lab.sum()), ens=out)


if __name__ == "__main__":
    cs, mode, w = sys.argv[1], sys.argv[2], int(sys.argv[3])
    cols = COLS[cs]["perception"] | (COLS[cs]["ego"] if mode == "all" else set())
    std = col_std(cs, cols)
    jobs = [(cs, cols, lv, sd, std, w) for lv in LEVELS for sd in (SEEDS if lv else [0])]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as p:
        res = p.map(run, jobs)
    json.dump(dict(std=std, mode=mode, w=w, results=res), open(f"noise_{cs}_{mode}_w{w}.json", "w"), indent=1)
    for r in res:
        print(r["level"], r["seed"], "TRV F1 %.3f" % np.mean([e["TRV"]["f1"] for e in r["ens"]]),
              "MV %.3f" % np.mean([e["MV"]["f1"] for e in r["ens"]]), "AV %.3f" % np.mean([e["AV"] for e in r["ens"]]))
