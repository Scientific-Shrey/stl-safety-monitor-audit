"""The paper's four ways to use an ensemble, offline: AV (average single formula), MV (majority
vote), TRV (sign of the summed robustness), LRV (the most confident formula decides).

Two offline protocols on the test runs:
  paper : violating run judged at tv-H, safe run at n-H (the paper's)
  fair  : violating run at tv-H, each safe run at every violating-run cut it reaches (weighted)
Usage: python voting.py <variant> [<variant> ...]   -> eval/voting_<variant>.json
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import ptstl, stl  # noqa
from data import H, load  # noqa
from mine import norm  # noqa
from evaluate import load_method, f1  # noqa


def formula_values(kind, f, rg, tr, ks):
    X = norm(tr, rg)
    if kind == "pt":
        return ptstl.signal(f, X)[np.asarray(ks) - 1]
    return np.array([stl.robustness(f, X[:, :k]) for k in ks])


def vote(rho):
    """rho [n_formulas, n_examples] -> dict of alarm arrays (True = predicts violation)."""
    with np.errstate(invalid="ignore"):
        av = rho < 0
        mv = av.sum(0) > rho.shape[0] / 2
        trv = np.nansum(rho, 0) < 0
        lrv = rho[np.nanargmax(np.abs(np.nan_to_num(rho)), 0), np.arange(rho.shape[1])] < 0
    return dict(AV=av, MV=mv, TRV=trv, LRV=lrv)


def ensemble_scores(ens, rows):
    U = [r for r in rows if r["unsafe"]]; S = [r for r in rows if not r["unsafe"]]
    cc = np.array([r["tv"] - H for r in U])
    ru = np.stack([np.array([formula_values(k, f, rg, r["trace"], [r["tv"] - H])[0] for r in U]) for k, f, rg in ens])
    rs_paper = np.stack([np.array([formula_values(k, f, rg, r["trace"], [r["n"] - H])[0] for r in S]) for k, f, rg in ens])
    rs_fair, w = [], []
    for r in S:
        ks = cc[cc <= r["n"]]
        rs_fair.append(np.stack([formula_values(k, f, rg, r["trace"], ks) for k, f, rg in ens])); w += [1 / len(ks)] * len(ks)
    rs_fair, w = np.concatenate(rs_fair, 1), np.array(w)
    vu, vp, vf = vote(ru), vote(rs_paper), vote(rs_fair)
    out = {}
    for m in ("AV", "MV", "TRV", "LRV"):
        if m == "AV":   # mean over the single formulas
            pf = [f1(vu[m][i].sum(), vp[m][i].sum(), (~vu[m][i]).sum()) for i in range(len(ens))]
            ff = [f1(vu[m][i].sum(), (vf[m][i] * w).sum(), (~vu[m][i]).sum()) for i in range(len(ens))]
            out[m] = dict(paper_f1=float(np.mean(pf)), fair_f1=float(np.mean(ff)))
        else:
            out[m] = dict(paper_f1=f1(vu[m].sum(), vp[m].sum(), (~vu[m]).sum()),
                          fair_f1=f1(vu[m].sum(), (vf[m] * w).sum(), (~vu[m]).sum()))
    return out


if __name__ == "__main__":
    rows = load()["test"]
    from prep import preprocess
    for variant in sys.argv[1:]:
        rv = [dict(r, trace=preprocess(r["trace"], ma_w=5)) for r in rows] if variant.endswith("_ma5") else rows
        per = [ensemble_scores(e, rv) for e in load_method(variant)]
        summ = {m: {k: [float(np.mean([p[m][k] for p in per])), float(np.std([p[m][k] for p in per]))]
                    for k in ("paper_f1", "fair_f1")} for m in ("AV", "MV", "TRV", "LRV")}
        (Path(__file__).parent.parent / "eval" / f"voting_{variant}.json").write_text(json.dumps(dict(per=per, summary=summ), indent=1))
        print(variant, {m: {k: round(v[0], 3) for k, v in d.items()} for m, d in summ.items()}, flush=True)
