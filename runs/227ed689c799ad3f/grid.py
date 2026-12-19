"""Uniform ranks above the fourth, binned by earlier separation."""

from itertools import combinations

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

TRIOS = np.array(list(combinations(range(10), 3)), np.int32)
WIDTH = 110
HIGH = 4.25
BINS = 4
NEAR = 18


def positions(block):
    # A cyclic 2-(6,3,2) design and its complement. 5 plays infinity.
    a, b, k = TRIOS.T
    side = np.where(
        k == 5,
        np.isin(b - a, (1, 4)),
        np.isin(b - a, (1, 4)).astype(int) + np.isin(k - b, (1, 4)) + np.isin(k - a, (1, 4)) == 1,
    )
    a, b, k = TRIOS[(k >= 6) | (side == bool(block % 2))].T
    turn = ((b - a) * 2 > k) | (((b - a) * 2 == k) & (a % 2 == 1))
    turn ^= (block // np.where(k >= 6, 1, 2)) % 2 == 1
    return np.stack((np.where(turn, b, a), np.where(turn, a, b), k), 1)


def marginal(rng, idx, passes):
    n = len(idx)
    p = 0.5 + (np.arange(n) - 0.5 * (n - 1)) / np.sqrt(n * n - 1.0)
    vals = np.empty((n, 9))
    for j in range(9):
        x = rng.permutation(p)
        if j < 3 and passes:
            g = ndtri(x)
            for _ in range(passes):
                for h in idx.T:
                    c = np.bincount(h, minlength=10)
                    u = np.bincount(h, weights=g, minlength=10) / np.maximum(1, c)
                    g -= 0.5 * u[h]
            x[np.argsort(g)] = p
        vals[:, j] = x
    return vals


def product_rule(rng, idx, priority):
    """Allocate every repeated placement across a refining tensor of probability cells."""
    code = 100 * idx[:, 0] + 10 * idx[:, 1] + idx[:, 2]
    out = np.empty((len(code), 9))
    for early in (True, False):
        ids = np.flatnonzero((idx[:, 2] < 6) == early)
        order = ids[np.argsort(code[ids], kind="stable")]
        count = np.unique(code[ids], return_counts=True)[1]
        r = int(count[0])
        assert np.all(count == r) and not r & (r - 1)
        m = len(count)
        rows = order.reshape(m, r)
        axes = (priority + list(range(9)) * 4)[: r.bit_length() - 1]
        stride = 1
        q = rng.permuted(np.broadcast_to(np.arange(r), (m, r)), axis=1)
        for j in range(9):
            b = 1 << axes.count(j)
            f = r // b
            sub = rng.permuted(np.broadcast_to(np.arange(f), (m, b, f)), axis=2)
            fine = (q // stride) % b
            slot = q % stride + (q // (stride * b)) * stride
            local = fine * f + sub[np.arange(m)[:, None], fine, slot]
            shifts = rng.permuted(np.broadcast_to(np.arange(m)[:, None], (m, r)), axis=0)
            rank = local * m + shifts[np.arange(m)[:, None], local]
            out[rows, j] = 0.5 + (rank - (m * r - 1) * 0.5) / np.sqrt(float(m * r) ** 2 - 1.0)
            stride *= b
    return out


def spread(u, power, bins, near):
    n = len(u)
    index = np.argsort(u)
    count = near * n // WIDTH
    s = (np.arange(n + 1) / n) ** power
    lo = s[:-1].copy()
    hi = s[1:].copy()
    mass = np.diff(s) * n
    for h in np.array_split(np.arange(count), bins):
        if len(h):
            lo[h] = s[h[0]]
            hi[h] = s[1 + h[-1]]
            mass[h] = mass[h].mean()
    move = np.arange(n) < count
    a = 1 - np.sqrt(1 - lo)
    b = 1 - np.sqrt(1 - hi)
    d = np.where(move, (a + b) * 0.5, 1 - np.sqrt(1 - u[index] ** power))
    width = np.where(move, (b - a) * 0.5, 0.0)
    inv = np.argsort(index)
    return d[inv], width[inv], mass[inv]


def calibrate(idx, weights, size, strength):
    # Exact 1/10 per label, shrink imbalance between ordered leader pairs.
    pair = 10 * idx[:, [0, 0, 2]] + idx[:, [1, 2, 0]]
    q = pair % 10
    total = np.bincount(pair.ravel(), weights=(weights[:, None] * size).ravel(), minlength=100)
    relative = weights[:, None] / (1 + 90 * strength * total[pair])
    ans = np.bincount(q.ravel(), weights=(relative * size).ravel(), minlength=10)
    return relative / (10 * ans[q])


def grid(
    index,
    seed,
    *,
    bins=BINS,
    near=NEAR,
    power=1.4,
    zpower=1.0,
    passes=2,
    high=HIGH,
    strength=0.5,
    shrink=1.0,
    priority=None,
):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([positions(j) for j in index])
    m = len(idx)
    v = marginal(rng, idx, passes) if priority is None else product_rule(rng, idx, priority)
    d, h, mass = spread(v[:, 0], power, bins, near)
    f = betaincinv(7, 4, v[:, 1])
    z = v[:, 2] ** zpower
    lo = z * (1 - d)
    hi = lo + d
    # Everything is conditioned on all ten values below high.
    H = ndtr(high)
    left = ndtri(H * (f + (1 - f) * lo))
    right = ndtri(H * (f + (1 - f) * hi))
    inc = ndtri(H * f)
    x = np.empty((m, 10))
    ar = np.arange(m)
    free = np.ones((m, 10), bool)
    free[ar[:, None], idx] = False
    slots = rng.permuted(np.nonzero(free)[1].reshape(-1, 7), axis=1)
    lower = np.cumprod(v[:, 3:] ** (1 / np.arange(6, 0, -1)), axis=1)
    x[ar[:, None], slots] = ndtri(H * f[:, None] * np.column_stack((np.ones(m), lower)))
    x[ar[:, None], idx] = np.column_stack((right, left, inc))
    norm = H * (1 - f)
    slopes = (
        (h * norm * shrink * np.sqrt(2 * np.pi))[:, None]
        * np.c_[1 - z, -z]
        * np.exp(0.5 * np.c_[right, left] ** 2)
    )
    # Keep both moving ranks ordered and inside the truncation at either edge.
    delta = np.diff(np.column_stack([inc, left, right, np.full(m, high)]), axis=1)
    motion = np.abs(
        np.diff(np.column_stack([np.zeros(m), slopes[:, 1], slopes[:, 0], np.zeros(m)]), axis=1)
    )
    limit = np.divide(delta, motion, out=np.full_like(delta, np.inf), where=motion > 0).min(1)
    slopes *= np.minimum(1.0, (1.0 - 1e-10) * limit)[:, None]
    wt = mass * v[:, 2] ** (zpower - 1) * np.where(idx[:, 2] < 6, 2.0, 1.0)
    wt /= wt.sum()
    mean = d - h * h / (3 * (1 - d))
    size = np.column_stack((z * (1 - mean), mean, (1 - z) * (1 - mean)))
    a = calibrate(idx, wt, size, strength * len(index))
    tab = np.column_stack((x, idx, slopes, h * shrink / (1 - d), norm, np.full(m, high), a))
    return tab, wt, size
