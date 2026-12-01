"""Non-STL reference: a gradient-boosted tree classifier on the same 10 observable
signals and the same length-matched training examples as the "pt_online" monitors.
Features at step k: current value, and mean / min / max over the last AMAX steps,
for each signal (causal, so it runs online exactly like the past-time formulas).
It is not interpretable; it only shows how much a monitor could get out of these signals."""
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from common import H, VARS
from mine_fair import AMAX, examples


def features(cs, tr):
    """[time, feature] for every prefix length k = 1..n (row k-1)."""
    X = tr[VARS[cs]].astype(np.float64)
    a = AMAX[cs]
    pad = np.repeat(X[:, :1], a, axis=1); xp = np.concatenate([pad, X], axis=1)
    s = a + 1
    mn = minimum_filter1d(xp, s, axis=1, mode="nearest")[:, s // 2: s // 2 + X.shape[1]]
    mx = maximum_filter1d(xp, s, axis=1, mode="nearest")[:, s // 2: s // 2 + X.shape[1]]
    cs_ = np.cumsum(np.concatenate([np.zeros((X.shape[0], 1)), xp], axis=1), axis=1)
    mean = (cs_[:, s:] - cs_[:, :-s])[:, -X.shape[1]:] / s
    return np.concatenate([X, mean, mn, mx]).T


def train(cs, rows, seed=0, n_online=3, n_pos=2):
    rng = np.random.default_rng(seed)
    cc = np.array([r["tv"] - H for r in rows if r["unsafe"]])
    Xs, ys = [], []
    for r, c, u in examples(rows, cc, rng, n_online, n_pos, amin=10):
        Xs.append(features(cs, r["trace"][:, :c])[-1]); ys.append(u)
    w = np.where(ys, 0.5 / np.mean(ys), 0.5 / (1 - np.mean(ys)))   # class-balanced, like the STL cost
    return HistGradientBoostingClassifier(random_state=seed).fit(np.array(Xs), np.array(ys), sample_weight=w)


def run(cs, model, r):
    end = r["tv"] if r["unsafe"] else r["n"]
    p = model.predict_proba(features(cs, r["trace"][:, :end]))[:, 1]
    return np.arange(1, end + 1), (0.5 - p)[None, :]        # low = alarm, alarm when p > 0.5
