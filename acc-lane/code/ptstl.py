"""Past-time bounded STL: the monitor grammar we propose.

  phi ::= x_k < c | not phi | phi and phi | phi or phi
        | H[a] phi      ("historically": phi held at every step of the last a steps)
        | O[a] phi      ("once": phi held at some step of the last a steps)

The robustness at step k only depends on samples k-a..k (windows are cut at the
start of the run). So a verdict never depends on how long the run will be or on
the absolute time, and the whole robustness signal of a run is one pass of
sliding-window min/max, which is what an online monitor would compute anyway.

Formulas are nested tuples: ("pred", var, c) | ("not", f) | ("and"/"or", f, g) |
("hist"/"once", a, f). Signals are arrays [..., time]; any leading axes are batch axes.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d


def _causal(sig, a, op):
    """out[..., i] = op(sig[..., max(0, i - a) .. i])."""
    a = int(round(a))
    if a <= 0:
        return sig
    pad = np.repeat(sig[..., :1], a, axis=-1)          # edge value = window cut at run start
    xp = np.concatenate([pad, sig], axis=-1)
    s = a + 1
    f = minimum_filter1d if op == "min" else maximum_filter1d
    out = f(xp, s, axis=-1, mode="nearest")
    return out[..., s // 2: s // 2 + sig.shape[-1]]


def signal(f, X):
    """Robustness signal of f over X[..., var, time]; returns [..., time]."""
    k = f[0]
    if k == "pred":
        return f[2] - X[..., f[1], :]
    if k == "not":
        return -signal(f[1], X)
    if k in ("and", "or"):
        l, r = signal(f[1], X), signal(f[2], X)
        return np.minimum(l, r) if k == "and" else np.maximum(l, r)
    s = signal(f[2], X)
    return _causal(s, f[1], "min" if k == "hist" else "max")


def size(f):
    k = f[0]
    if k == "pred":
        return 1
    if k == "not":
        return 1 + size(f[1])
    if k in ("and", "or"):
        return 1 + size(f[1]) + size(f[2])
    return 1 + size(f[2])


def span(f):
    """How many past steps the formula can look at."""
    k = f[0]
    if k == "pred":
        return 0
    if k == "not":
        return span(f[1])
    if k in ("and", "or"):
        return max(span(f[1]), span(f[2]))
    return int(round(f[1])) + span(f[2])


def to_string(f, ranges=None, names=None):
    k = f[0]
    if k == "pred":
        c = f[2] if ranges is None else f[2] * (ranges[f[1]][1] - ranges[f[1]][0]) + ranges[f[1]][0]
        nm = names[f[1]] if names else f"x{f[1]}"
        return f"{nm} < {c:.4g}"
    if k == "not":
        return f"not ({to_string(f[1], ranges, names)})"
    if k in ("and", "or"):
        return f"({to_string(f[1], ranges, names)}) {k} ({to_string(f[2], ranges, names)})"
    return f"{'H' if k == 'hist' else 'O'}[{int(round(f[1]))}] ({to_string(f[2], ranges, names)})"


def to_json(f):
    return f if f[0] == "pred" else [f[0]] + [to_json(x) if isinstance(x, tuple) else x for x in f[1:]]


def from_json(j):
    if j[0] == "pred":
        return ("pred", int(j[1]), float(j[2]))
    return tuple([j[0]] + [from_json(x) if isinstance(x, list) else x for x in j[1:]])


if __name__ == "__main__":   # self-test against a naive implementation
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 2, 50))
    f = ("and", ("hist", 7, ("pred", 0, 0.3)), ("once", 4, ("not", ("pred", 1, -0.2))))
    s = signal(f, X)
    for b in range(3):
        for i in range(50):
            h = min(0.3 - X[b, 0, max(0, i - 7): i + 1])
            o = max(-(-0.2 - X[b, 1, max(0, i - 4): i + 1]))
            assert abs(s[b, i] - min(h, o)) < 1e-12
    print("ok", to_string(f))
