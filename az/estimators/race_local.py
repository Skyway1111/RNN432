"""Propagate a locally projected slope through each gate as the gap widens."""
from itertools import pairwise

import numpy as np

from az.estimators import race
from az.model import SAMPLE_OPS
from az.ops import FN

LEVEL_OPS = 900_000


def project(z, end, width):
    """Endpoint of the affine response whose slope matches the conditional mean derivative."""
    h = np.maximum(end, 0)
    cross = end * z < 0
    delta = end[cross] - z[cross]
    u = -z[cross] / delta
    before = np.expm1(-3 * width * u) / np.expm1(-3 * width)
    h[cross] -= abs(delta) * (before - u)
    return h, int(cross.sum())


def predict(w, f, mode="mean"):
    pre, logits = race.anchor(w, f)
    ops = 36000 + (SAMPLE_OPS + 160) * len(f.x)
    acc = np.ones_like(f.pair, dtype=float)
    s, ids = np.nonzero(f.pair != logits.argmax(1))
    q = f.pair[s, ids]
    p = np.where(f.upper[ids], f.pair[1 - s, ids], f.other[ids])
    start = np.minimum(p, q)
    order = np.argsort(start)
    start, ids, s, q, p = (x[order] for x in (start, ids, s, q, p))
    pre = pre[:, ids]
    fixed = pre > 0 if mode == "frozen" else None
    unit = {"mean": 4, "frozen": 2, "secant": 2}[mode]
    m = logits[ids, q, None] - logits[ids]
    acc[s, ids] = 0
    x = f.x[ids].copy()
    for k, (a, b) in enumerate(pairwise(race.EDGES)):
        row = np.arange(len(ids))
        dp, dq = f.move[ids, k].T
        x[row, p] += dp
        x[row, q] += dq
        first = np.where(p < q, dp, dq)
        ends = np.bincount(start, minlength=10).cumsum()
        h = np.empty((0, 16))
        old = 0
        for t, stop in enumerate(ends):
            z = pre[t, :stop]
            end = np.empty_like(z)
            end[:old] = h @ w.Wh.T + x[:old, t, None] * w.Wi
            end[old:] = z[old:] + first[old:stop, None] * w.Wi
            if mode == "mean":
                h, crosses = project(z, end, b - a)
                ops += (FN + 10) * crosses
            elif mode == "frozen":
                h = np.where(fixed[t, :stop], end, 0)
            else:
                h = np.maximum(end, 0)
            pre[t, :stop] = end
            ops += 256 * old + 16 * unit * stop
            old = stop
        out = h @ w.Wo.T
        right = out[row, q, None] - out
        acc[s, ids] += np.exp(-3*a) * race.interval(m, right-m, b-a, b-a, q)
        ops += (160 + 250) * len(ids)
        lost = right.argmin(1) != q
        acc[s[~lost], ids[~lost]] += np.exp(-3*b)
        if not lost.any() or b == race.EDGES[-1]:
            break
        start, ids, s, q, p, x, m = (v[lost] for v in (start, ids, s, q, p, x, right))
        pre = pre[:, lost]
        if fixed is not None:
            fixed = fixed[:, lost]
    return acc, int(ops)


def faces(n):
    return race.faces(n, local=True)


def solve(w, n, mode="mean"):
    f = faces(n)
    prob, ops = predict(w, f, mode)
    return float(prob.mean(0) @ f.mass), ops


def estimate(w, budget):
    return solve(w, min(8, max(1, int(budget // LEVEL_OPS))))
