"""Second-argmax as two competing exponential gaps. Propagate the mean response to opening the nearer tie.

See research/angles/race.md. No untied inputs are run through the network.
"""
from functools import cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy.special import betaincinv, ndtri, roots_legendre

from az.model import SAMPLE_OPS
from az.ops import FN

SHORT, LONG = 1 / 18, 1 / 3
LEVEL_OPS = 800_000  # typical cost per 90 faces, for budget selection only


class Faces(NamedTuple):
    x: np.ndarray        # tie, once per unordered pair and context
    pair: np.ndarray     # possible labels, one per orientation
    other: np.ndarray    # position of the unpaired member of the top three
    upper: np.ndarray    # gap M-S opens first, versus S-T
    mass: np.ndarray
    move: np.ndarray     # mean increments of M and S at each scale


def twice(x):
    """Multiply by the generator of GF(8), modulo x³+x+1."""
    return (x << 1) ^ (11 * (x >> 2))


@cache
def faces(n, local=False, *, local_response=None):
    if not 1 <= n <= 8:
        raise ValueError("Expected 1 to 8 contexts per pair")
    side, j, k = np.indices((2, 45, n)).reshape(3, -1)
    if local:
        # Pair both excess nodes first, then the two halves of the T rule.
        k = np.array([0, 4, 2, 6, 1, 5, 3, 7])[k]
    a, b = np.triu_indices(10, 1)
    pair = np.array([a[j], b[j]])
    a, b = pair
    t = np.arange(8)
    free = t + (t >= a[:, None]) + (t >= b[:, None] - 1)
    # Nine perfect matchings of K10. The first and last share a row of the eight-run rule.
    group = ((a + np.where(b == 9, a, b)) % 9) % 8
    slot = group ^ twice(k)
    corner = group ^ twice(twice(k))
    code = twice(group) ^ k
    places = np.take_along_axis(free, slot[:, None] ^ np.arange(8), axis=1)

    if local:
        r, weights = roots_legendre(4)
        v = (1 + r) / 2
        u = v**1.5
        weights *= np.sqrt(v)
    else:
        # Split T at zero. Above it match three moments in conditional probability coordinates.
        f = 56 / 1024  # at most two positive inputs
        u = np.r_[f / 2, f + (1 - f) * (0.5 + np.arange(-1, 2) / np.sqrt(8))]
        weights = np.r_[f, np.repeat((1 - f) / 3, 3)]
    mass = weights[code % 4] * (2 - side)
    mass /= mass.sum()
    # 16 distinct (side, T, excess) combinations regardless of budget.
    upper, h = np.indices((2, 8)).reshape(2, -1)
    tail = 1 - betaincinv(8, 3, u)[h % 4]
    v = 0.5 + (h // 4 - 0.5) / np.sqrt(3)
    maximum = tail * v ** (1 / (1 + upper))
    second = np.where(upper, maximum, tail)
    # Uniform spacings on the 7-simplex. Match their covariance by enlarging one of the eight gaps.
    rank = np.arange(1, 8)
    lower = rank / 12 + (np.arange(8)[:, None] < rank) / 3
    low = ndtri((1 - tail[:4, None, None]) * lower)
    idx = 8 * side + code
    x = np.empty((len(idx), 10))
    row = np.arange(len(idx))
    x[row, pair] = -ndtri(second)[idx]
    x[row, places[:, 0]] = -ndtri(np.where(upper, tail, maximum))[idx]
    x[row[:, None], places[:, 1:]] = low[code % 4, corner]

    p = np.stack([maximum, second], axis=1)
    if local_response is None:
        local_response = local
    if local_response:
        delta = increments(p)
    else:
        # Four-point Gauss-Laguerre for E[X(D)-X(0)], D exponential. Only scalar inverse CDFs.
        r, w = np.polynomial.laguerre.laggauss(4)
        decay = np.exp(-np.outer([SHORT, LONG], [2, 1])[:, :, None] * r)
        delta = ndtri(p)[:, None] - ndtri(p[:, None, :, None] * decay) @ w
    return Faces(x, pair, places[:, 0], side.astype(bool), mass, delta[idx])


EDGES = (0., 0.04, 0.15, 0.5)


def increments(p):
    """Average each moving input's derivative under the gap density within each interval."""
    r, w = roots_legendre(4)
    delta = []
    for a, b in pairwise(EDGES):
        t = a + (b - a) * (1 + r) / 2
        weight = w * np.exp(-3 * t)
        speed = np.array([2., 1.])[:, None]
        tail = p[:, :, None] * np.exp(-speed * t)
        slope = speed * tail * np.sqrt(2 * np.pi) * np.exp(0.5 * ndtri(tail)**2)
        delta.append((b - a) * (slope @ weight) / weight.sum())
    return np.stack(delta, axis=1)


def rectify(z, g, mode):
    """Given preactivation z+gU, U unit exponential, return mean ReLU change from z."""
    on = z > 0
    if mode == "frozen":
        return np.where(on, g, 0), 0
    if mode == "secant":
        return np.maximum(z + g, 0) - np.maximum(z, 0), 0
    cross = z * g < 0
    out = np.where(on | ((z == 0) & (g > 0)), g, 0)
    # For a closing gate g is negative. Both directions add the positive convexity correction.
    out[cross] += np.abs(g[cross]) * np.exp(z[cross] / g[cross])
    return out, int(cross.sum())


def response(w, pre, f, ids, p, q, scale, mode):
    """Start each projected recurrence at its first moving input. pre is shared across both scales."""
    row = np.arange(len(ids))
    dx = np.zeros((len(ids), 10))
    dx[row, p], dx[row, q] = f.move[ids, scale].T
    start = np.minimum(p, q)
    order = np.argsort(start)
    ends = np.bincount(start, minlength=10).cumsum()
    dx, ids = dx[order], ids[order]
    g = np.empty((len(ids), 16))
    ops = 70 * len(ids)
    unit = {"mean": 6, "secant": 4, "frozen": 2}[mode]
    old = 0
    for t, end in enumerate(ends):
        g[:old] = g[:old] @ w.Wh.T
        g[old:end] = 0
        g[:end] += dx[:end, t, None] * w.Wi
        g[:end], crosses = rectify(pre[t, ids[:end]], g[:end], mode)
        ops += 256 * old + 16 * unit * end + (FN + 5) * crosses
        old = end
    out = np.empty((len(ids), 10))
    out[order] = g @ w.Wo.T
    return out[row, q, None] - out, int(ops + (160 + 170) * len(ids))


def interval(m, change, duration, limit, q):
    """Exponential mass of a simultaneous win over all rivals on an affine segment."""
    root = np.divide(-duration * m, change, out=np.zeros_like(m), where=change != 0)
    lo = np.maximum(0, np.where(change > 0, root, -np.inf).max(1))
    hi = np.minimum(limit, np.where(change < 0, root, np.inf).min(1))
    tied = (m == 0) & (np.arange(10) < q[:, None])
    ok = (lo < hi) & ~(((m < 0) | tied) & (change == 0)).any(1)
    mass = np.zeros(len(m))
    mass[ok] = np.exp(-3 * lo[ok]) - np.exp(-3 * hi[ok])
    return mass


def anchor(w, f):
    pre = []
    h = np.zeros((len(f.x), 16))
    for v in f.x.T:
        z = h @ w.Wh.T + v[:, None] * w.Wi
        pre.append(z)
        h = np.maximum(0, z)
    pre = np.stack(pre)
    logits = h @ w.Wo.T
    return pre, logits


def predict(w, f, mode="mean"):
    """Return conditional correctness for each face and both labels, plus total work."""
    pre, logits = anchor(w, f)
    ops = 24000 + (SAMPLE_OPS + 160) * len(f.x)
    acc = np.ones_like(f.pair, dtype=float)
    # A label already winning as its gap opens is presumed safe from there on.
    s, ids = np.nonzero(f.pair != logits.argmax(1))
    q = f.pair[s, ids]
    p = np.where(f.upper[ids], f.pair[1 - s, ids], f.other[ids])
    m = logits[ids, q, None] - logits[ids]
    change, work = response(w, pre, f, ids, p, q, 0, mode)
    acc[s, ids] = interval(m, change, SHORT, SHORT, q)
    mid = m + change
    lost = mid.argmin(1) != q
    acc[s[~lost], ids[~lost]] += np.exp(-3 * SHORT)

    s, ids, q, p = s[lost], ids[lost], q[lost], p[lost]
    long, extra = response(w, pre, f, ids, p, q, 1, mode)
    tail = interval(mid[lost], long - change[lost], LONG - SHORT, np.inf, q)
    acc[s, ids] += np.exp(-3 * SHORT) * tail
    return acc, ops + work + extra


def solve(w, n, mode="mean"):
    f = faces(n)
    prob, ops = predict(w, f, mode)
    return float(prob.mean(0) @ f.mass), ops


def estimate(w, budget):
    return solve(w, min(8, max(1, int(budget // LEVEL_OPS))))
