"""Trace preprocessing shared by mining and evaluation: optional sensor noise,
optional causal moving average, recomputing the derived difference signals
afterwards (as the extension's noise test does by noising the raw CSV columns)."""
import numpy as np
import pandas as pd

# raw sensor rows that get noise (same columns as extensions/code/noise.py, mode "all")
NOISY = {"lead_follower": [16, 17, 18, 19, 23, 24, 3, 4],
         "traffic_cones": [18, 20, 21, 22, 23, 25, 26, 17, 15]}
# derived rows: (row, source row, lag)
DERIVED = {"lead_follower": [(20, 16, 1), (21, 17, 10), (25, 19, 50)],
           "traffic_cones": [(27, 20, 10), (28, 25, 10)]}
UNK = 99999.99


def diff(x, lag):
    out = np.zeros_like(x)
    out[lag:] = x[lag:] - x[:-lag]
    return out


def ma(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def preprocess(cs, tr, std=None, level=0.0, ma_w=1, rng=None):
    """tr: [var, time] float array (a copy is returned)."""
    if level == 0 and ma_w <= 1:
        return tr
    tr = tr.astype(np.float64).copy()
    for v in NOISY[cs]:
        x = tr[v]
        ok = np.isfinite(x) & (x != UNK)
        if level > 0:
            x[ok] += rng.normal(0, level * std[v], ok.sum())
        if ma_w > 1:
            x[ok] = ma(x[ok], ma_w)
        tr[v] = x
    for d, s, lag in DERIVED[cs]:
        tr[d] = diff(tr[s], lag)
    return tr


def signal_std(cs, rows):
    allv = np.concatenate([r["trace"] for r in rows], axis=1)
    out = {}
    for v in NOISY[cs]:
        x = allv[v]; x = x[np.isfinite(x) & (x != UNK)]
        out[v] = float(x.std())
    return out
