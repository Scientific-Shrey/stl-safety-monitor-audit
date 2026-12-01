"""Re-evaluate every learned formula shipped in ObSTLearn/RESULTS on the shipped
test traces, using our own STL evaluator (stl.py) and loader (loaders.py),
and recompute AV / MV / TRV / LRV metrics.

Usage: python reevaluate.py <path-to-ObSTLearn-repo> <out-dir>
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import loaders  # noqa: E402
import stl  # noqa: E402

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

CASES = {
    "lead_follower": ("lead-follower", [("testing_main", range(1, 201)), ("testing_additional", range(201, 401))]),
    "traffic_cones": ("traffic-cones", [("testing_main", range(2001, 2201)), ("testing_additional", range(4201, 4401))]),
}


def configs(res_dir):
    yield "original", 100, res_dir / "original"
    for h in ("50", "150"):
        yield f"horizon_{h}", int(h), res_dir / "different_horizon" / h
    for d in sorted((res_dir / "different_imbalance").iterdir()):
        if d.is_dir():
            yield f"imbalance_{d.name}", 100, d
    for d in sorted((res_dir / "different_size").iterdir()):
        if d.is_dir():
            yield f"size_{d.name.split('_')[1]}", 100, d


def parse_testing(path):
    txt = path.read_text()
    blocks = re.split(r"#####\s+\d+\s+#####", txt.split("### Average results")[0])[1:]
    out = []
    for b in blocks:
        f = re.search(r"Formula:\s*\n\s*(.+)", b).group(1).strip()
        g = lambda k: int(re.search(rf"Number of {k}\s*:\s*(\d+)", b).group(1))
        out.append(dict(formula=f, tp=g("true positives"), fp=g("false positives"),
                        fn=g("false negatives"), tn=g("true negatives")))
    ens = {}
    for name, key in (("MV", "majority voting"), ("TRV", "average robustness"), ("LRV", "largest robustness")):
        seg = txt.split(f"Evaluation with {key}" if name != "MV" else "Evaluation majority voting")[1]
        g = lambda k: int(re.search(rf"Number of {k}: (\d+)", seg).group(1))
        ens[name] = dict(tp=g("true positives"), fp=g("false positives"), fn=g("false negatives"), tn=g("true negatives"))
    return out, ens


def metrics(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(msc=(fp + fn) / (tp + fp + fn + tn), precision=p, recall=r, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def confusion(alarm, unsafe):
    alarm, unsafe = np.asarray(alarm), np.asarray(unsafe)
    return (int((alarm & unsafe).sum()), int((alarm & ~unsafe).sum()),
            int((~alarm & unsafe).sum()), int((~alarm & ~unsafe).sum()))


cache = {}
all_results = {}
for cs, (res_name, parts) in CASES.items():
    res_dir = REPO / "RESULTS" / res_name
    for cfg, horizon, cdir in configs(res_dir):
        key = (cs, horizon)
        if key not in cache:
            safe, unsafe = [], []
            for sub, idx in parts:
                s, u = loaders.collect(cs, REPO / "data" / cs / "final_datasets" / sub, idx, horizon)
                safe += s; unsafe += u
            traces = [t for _, t in safe] + [t for _, t in unsafe]
            ids = [i for i, _ in safe] + [i for i, _ in unsafe]
            cache[key] = (traces, np.array([False] * len(safe) + [True] * len(unsafe)), ids)
        traces, is_unsafe, ids = cache[key]
        ens_dirs = sorted([d for d in cdir.iterdir() if (d / "testing.text").exists()],
                          key=lambda d: int(d.name.split("_")[0]))
        rows = []
        for ed in ens_dirs:
            forms, ens_paper = parse_testing(ed / "testing.text")
            trees = [stl.parse(f["formula"]) for f in forms]
            rob = np.array([[stl.robustness(t, tr) for tr in traces] for t in trees])  # [10, T] quantitative
            sat = np.array([[stl.robustness(t, tr, boolean=True) >= 0 for tr in traces] for t in trees])  # boolean verdicts
            single = []
            per_formula_match = 0
            for f, sv in zip(forms, sat):
                tp, fp, fn, tn = confusion(~sv, is_unsafe)
                single.append(metrics(tp, fp, fn, tn))
                per_formula_match += (tp, fp, fn, tn) == (f["tp"], f["fp"], f["fn"], f["tn"])
            av = {k: float(np.mean([s[k] for s in single])) for k in ("msc", "precision", "recall", "f1")}
            # AV and MV use the boolean verdicts (as in the authors' code); TRV and LRV use robustness values.
            n_unsat = (~sat).sum(0)
            n_sat = sat.sum(0)
            k = len(forms)
            # Majority voting exactly as coded in final_evaluation.py: a 5-5 tie counts as "no alarm" on
            # unsafe traces but as "alarm" on safe traces (asymmetric tie rule).
            mv_alarm = np.where(is_unsafe, n_sat < k / 2, n_unsat >= k / 2)
            mv_strict = n_unsat > k / 2  # consistent rule: alarm only on a strict majority
            with np.errstate(invalid="ignore"):
                total = rob.sum(0)
            # TRV exactly as coded: unsafe trace -> alarm unless total >= 0; safe trace -> alarm if total < 0.
            # A NaN total (+inf and -inf from empty time windows on short traces) therefore always counts
            # as a correct verdict. trv_nan_neutral treats NaN as "no alarm" on every trace instead.
            trv_alarm = np.where(is_unsafe, ~(total >= 0), total < 0)
            trv_nan_neutral = total < 0
            idx = np.argmax(np.abs(rob), axis=0)
            largest = rob[idx, np.arange(rob.shape[1])]
            lrv_alarm = largest < 0
            ours = {"MV": metrics(*confusion(mv_alarm, is_unsafe)), "TRV": metrics(*confusion(trv_alarm, is_unsafe)),
                    "LRV": metrics(*confusion(lrv_alarm, is_unsafe)), "MV_strict": metrics(*confusion(mv_strict, is_unsafe)),
                    "TRV_nan_neutral": metrics(*confusion(trv_nan_neutral, is_unsafe))}
            match = {m: all(ours[m][q] == ens_paper[m][q] for q in ("tp", "fp", "fn", "tn")) for m in ("MV", "TRV", "LRV")}
            rows.append(dict(ensemble=ed.name, AV=av, **ours, authors=ens_paper,
                             per_formula_match=per_formula_match, n_formulas=k, ensemble_match=match,
                             formulas=[f["formula"] for f in forms],
                             n_inf=int(np.isinf(rob).sum()), n_nan_total=int(np.isnan(total).sum()),
                             n_nan_total_unsafe=int(np.isnan(total[is_unsafe]).sum())))
            np.save(OUT / f"rob_{cs}_{cfg}_{ed.name.split('_')[0]}.npy", rob)
            np.save(OUT / f"sat_{cs}_{cfg}_{ed.name.split('_')[0]}.npy", sat)
            print(cs, cfg, ed.name, f"formulas matched {per_formula_match}/{k}", match,
                  f"TRV F1 {ours['TRV']['f1']:.3f}", flush=True)
        all_results[f"{cs}/{cfg}"] = rows
        (OUT / "results.json").write_text(json.dumps(all_results, indent=1))
    np.save(OUT / f"labels_{cs}.npy", cache[(cs, 100)][1])
    (OUT / f"ids_{cs}.json").write_text(json.dumps(cache[(cs, 100)][2]))
print("done")
