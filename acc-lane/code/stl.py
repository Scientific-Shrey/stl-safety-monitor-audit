"""Minimal discrete-time STL robustness evaluator (our own re-implementation).

Supports the fragment ObSTLearn produces: predicates `pi[0][k] < c` / `> c`,
not, and, or, always[a:b], eventually[a:b] (bounds optional, `end_trace` allowed).
Time is the sample index, as in the authors' RTAMT setup (time = 0..N-1,
bounds rounded to the nearest integer). Windows are truncated at the end of the
trace; an empty window gives -inf for eventually and +inf for always.
"""
import re
import numpy as np

_TOK = re.compile(r"\s*(\(|\)|\[[^\]]*\]|not\b|always\b|eventually\b|and\b|or\b|pi\[0\]\[\d+\]|<=|>=|<|>|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def tokenize(s):
    s = s.strip()
    pos, out = 0, []
    while pos < len(s):
        m = _TOK.match(s, pos)
        if not m:
            raise ValueError(f"cannot tokenize at {s[pos:pos+30]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, expect=None):
        tok = self.peek()
        if expect is not None and tok != expect:
            raise ValueError(f"expected {expect}, got {tok}")
        self.i += 1
        return tok

    def expr(self):
        node = self.unary()
        op = None
        while self.peek() in ("and", "or"):
            o = self.take()
            if op is not None and o != op:
                raise ValueError("mixed and/or without parentheses")
            op = o
            node = (op, node, self.unary())
        return node

    def unary(self):
        tok = self.peek()
        if tok == "not":
            self.take()
            return ("not", self.unary())
        if tok in ("always", "eventually"):
            self.take()
            a, b = "0", "inf"
            if self.peek() and self.peek().startswith("["):
                a, b = self.take()[1:-1].split(":")
            return (tok, a.strip(), b.strip(), self.unary())
        if tok == "(":
            self.take()
            node = self.expr()
            self.take(")")
            return node
        if tok and tok.startswith("pi"):
            var = int(re.findall(r"\d+", self.take())[1])
            rel = self.take()
            c = float(self.take())
            return ("pred", var, rel, c)
        raise ValueError(f"unexpected token {tok}")


def parse(formula):
    p = _Parser(tokenize(formula))
    node = p.expr()
    if p.peek() is not None:
        raise ValueError(f"trailing tokens: {p.t[p.i:]}")
    return node


def _bound(x, n):
    if x == "inf":
        return None
    if x == "end_trace":
        return n
    return int(round(float(x)))


def _window(sig, a, b, op):
    """out[t] = op(sig[t+a .. min(t+b, n-1)]); empty window -> identity element."""
    n = len(sig)
    ident = -np.inf if op is np.maximum else np.inf
    out = np.full(n, ident)
    if b is None or b >= n - 1:
        # suffix accumulate, shifted by a
        suf = op.accumulate(sig[::-1])[::-1]
        if a < n:
            out[: n - a] = suf[a:]
        return out
    w = b - a + 1
    padded = np.concatenate([sig, np.full(w, ident)])
    # sparse-table style doubling for sliding-window op
    cur, span = padded.copy(), 1
    res = np.full(len(padded), ident)
    rem, offset = w, 0
    while rem:
        if rem & 1:
            res[: len(padded) - offset] = op(res[: len(padded) - offset], cur[offset:])
            offset += span
        rem >>= 1
        if rem:
            nxt = np.full(len(padded), ident)
            nxt[: len(padded) - span] = op(cur[: len(padded) - span], cur[span:])
            cur, span = nxt, span * 2
    if a < n:
        out[: n - a] = res[a:n]
    return out


def robustness_signal(node, trace, boolean=False):
    """trace: 2-D array [var, time]. Returns robustness at every time step.

    boolean=True mimics the authors' satisfaction check (RTAMT output-robustness
    with only input variables): a predicate is +inf if it strictly holds and
    -inf otherwise, so `x < c` with x == c counts as a violation. With
    boolean=False (standard robustness) the same point has robustness 0, which
    the authors count as satisfied.
    """
    kind = node[0]
    n = trace.shape[1]
    rec = lambda sub: robustness_signal(sub, trace, boolean)
    if kind == "pred":
        _, var, rel, c = node
        x = trace[var]
        r = (c - x) if rel in ("<", "<=") else (x - c)
        if boolean:
            holds = (r >= 0) if rel in ("<=", ">=") else (r > 0)
            return np.where(holds, np.inf, -np.inf)
        return r
    if kind == "not":
        return -rec(node[1])
    if kind in ("and", "or"):
        l, r = rec(node[1]), rec(node[2])
        return np.minimum(l, r) if kind == "and" else np.maximum(l, r)
    if kind in ("always", "eventually"):
        _, a, b, sub = node
        s = rec(sub)
        op = np.minimum if kind == "always" else np.maximum
        return _window(s, _bound(a, n), _bound(b, n), op)
    raise ValueError(kind)


def robustness(node, trace, boolean=False):
    return float(robustness_signal(node, trace, boolean)[0])
