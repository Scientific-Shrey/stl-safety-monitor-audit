"""Monitor-side preprocessing: optional Gaussian sensor noise and a causal moving average.
Only the monitor's copy of the signals is changed; the car's controllers are not."""
import numpy as np
import pandas as pd
import sim

# continuous sensor channels that get noise (commands and camera confidence are left alone)
NOISY = [sim.OBS.index(s) for s in ("radar_range", "radar_rate", "ego_speed", "ego_accel",
                                     "steer", "cam_offset", "cam_heading")]


def ma(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def preprocess(tr, std=None, level=0.0, ma_w=1, rng=None):
    if level == 0 and ma_w <= 1:
        return tr
    tr = tr.astype(np.float64).copy()
    for v in NOISY:
        if level > 0:
            tr[v] += rng.normal(0, level * std[v], tr.shape[1])
        if ma_w > 1:
            tr[v] = ma(tr[v], ma_w)
    return tr


def signal_std(rows):
    allv = np.concatenate([r["trace"] for r in rows], axis=1)
    return {v: float(allv[v].std()) for v in NOISY}
