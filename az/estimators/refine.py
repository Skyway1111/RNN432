"""Positive quadrature over all ranks, eliminating the last-arriving leader by ReLU intervals."""

from ctypes import c_double, c_long
from functools import lru_cache

import numpy as np
from scipy.special import ndtri

from az.estimators.rank import LEVEL, SETUP, calibrate, oriented
from az.native import F64, I32, INT, kernel

LINE = 650
LAYOUT = 2152021
PRIORITY = "DFDFZFD"
AXES = "FDZY12345P"


def sweep(w, x, idx, high=8.0, limit=2**48, *, angular=False, charge_all=False):
    """Integrate winning intervals. Angular rows need unit norm excluding the varying slot.

    With charge_all the cap pays for all columns, retaining the support tests.
    """
    a, r, o = (np.ascontiguousarray(v.T, np.float64) for v in w)
    if (a.shape, r.shape, o.shape) != ((16,), (16, 16), (16, 10)):
        raise ValueError("expected a 16 x 10 biasless ReLU RNN")
    if (
        x.shape != (len(x), 10)
        or idx.shape != (len(x), 3)
        or not np.issubdtype(idx.dtype, np.integer)
        or np.any((idx < 0) | (idx >= 10))
        or np.any(idx[:, 2:] <= idx[:, :2])
        or np.any(idx[:, 0] == idx[:, 1])
    ):
        raise ValueError("invalid positions or input layout")
    out = np.zeros((len(x), 8))
    fn = kernel(
        __file__,
        "sweep",
        (INT, c_double, F64, F64, F64, F64, I32, c_long, F64, INT),
        "-march=native",
        "-mprefer-vector-width=512",
        "-fno-math-errno",
    )
    fn(
        len(x),
        high,
        a,
        r,
        o,
        np.ascontiguousarray(x, np.float64),
        np.ascontiguousarray(idx, np.int32),
        int(limit),
        out,
        int(angular) | (int(charge_all) << 1),
    )
    return out


def widths(repeats):
    # A full product for every placement in each block. Block length is O(sqrt(repeats)).
    depth = repeats.bit_length() - 1
    bits = min(depth, (depth + 7) // 2)
    order = (PRIORITY + AXES * ((bits + 9) // 10))[:bits]
    return 1 << np.array([order.count(a) for a in AXES])


def tensor(rng, sets, repeats):
    width = widths(repeats)
    count = int(width.prod())
    columns = sets * (repeats // count)
    unit = np.empty((columns, count, len(AXES)))
    cell = np.arange(count)
    stride = 1
    for t, bins in enumerate(width):
        coarse = cell // stride % bins
        reps = count // bins
        # Each column visits every fine bin once. Pooling columns gives a composite Gauss rule.
        row = cell % stride + (cell // stride // bins) * stride
        perm = rng.permuted(np.broadcast_to(np.arange(reps), (columns, bins, reps)), axis=2)
        sub = coarse * reps + perm[:, coarse, row]
        rank = rng.permuted(np.broadcast_to(np.arange(columns)[:, None], (columns, count)), axis=0)
        a = rank[np.arange(columns)[:, None], sub]
        shift = (2 * (a // 2) + 1 + (2 * (a % 2) - 1) / np.sqrt(3)) / columns
        unit[:, :, t] = (sub + shift) / count
        stride *= bins
    perm = rng.permuted(np.broadcast_to(cell, (columns, count)), axis=1)
    rows = unit[np.arange(columns)[:, None], perm].reshape(-1, sets, count, len(AXES))
    return rows.transpose(0, 2, 1, 3).reshape(-1, len(AXES))


def coordinates(n, rng):
    parts = []
    while n:
        size = 1 << (n.bit_length() - 1)
        idx = oriented(size)
        u = np.empty((len(idx), 10))
        for early, period in ((True, 4), (False, 2)):
            mask = (idx[:, 2] < 6) == early
            repeats = max(1, size // period)
            u[mask] = tensor(rng, int(mask.sum()) // repeats, repeats)
        parts.append((idx, u))
        n -= size
    return tuple(np.concatenate(v) for v in zip(*parts))


def fourth(u):
    """Inverse Beta(7,4) CDF. Solve for a value <=1/2 on either side by Halley's method."""
    cut = 176 / 1024
    y = np.empty_like(u)
    for k, mask in ((7, u < cut), (4, u >= cut)):
        p = u[mask] if k == 7 else 1 - u[mask]
        c = 120 if k == 7 else 210
        s = (p / c) ** (1 / k)
        end = ((cut if k == 7 else 1 - cut) / c) ** (1 / k)
        a = (10 - k) / (k + 1)
        b = (0.5 - end - a * end**2) / end**3
        t = s * (1 + s * (a + s * b))
        for _ in range(3):
            q = 1 - t
            t3, q3 = t * t * t, q * q * q
            if k == 7:
                f = t * t3 * t3 * (1 + q * (7 + q * (28 + 84 * q)))
                derivative = 840 * t3 * t3 * q3
            else:
                f = t * t3 * (1 + q * (4 + q * (10 + q * (20 + q * (35 + q * (56 + 84 * q))))))
                derivative = 840 * t3 * q3 * q3
            h = (f - p) / derivative
            t -= h / (1 - 0.5 * h * ((k - 1) / t - (10 - k) / q))
        y[mask] = t if k == 7 else 1 - t
    return y


def fill_ranks(idx, u, f, d, v):
    """Place the earlier leaders, the fourth value and the conditional lower order statistics."""
    h = np.arange(len(idx))
    free = np.ones((len(h), 10), bool)
    free[h[:, None], idx] = False
    free = np.nonzero(free)[1].reshape(-1, 7)
    # Decode one uniform coordinate in radix 7,6,...,2 for all 7! lower placements.
    t = u[:, 9]
    for a in range(6):
        p = t * (7 - a)
        j = p.astype(int)
        t = p - j
        free[:, a], free[h, a + j] = free[h, a + j], free[:, a].copy()
    x = np.empty((len(h), 10))
    x[h[:, None], idx] = np.column_stack([f + (1 - f) * (v + d), f + (1 - f) * v, f])
    x[h, free[:, 0]] = f
    lower = np.cumprod(u[:, 3:9] ** (1 / np.arange(6, 0, -1)), axis=1)
    x[h[:, None], free[:, 1:]] = f[:, None] * lower
    return x


@lru_cache(40)
def grid(n, seed=LAYOUT):
    n = int(n)
    if n < 1:
        raise ValueError("positive level required")
    eps = 0.1 / (n * LEVEL)
    idx, u = coordinates(n, np.random.default_rng(seed))
    f = fourth(u[:, 0])
    d = 1 - np.sqrt(1 - u[:, 1] ** (4 / 3))
    v = (1 - d) * u[:, 2]
    size = np.column_stack([v, d, 1 - d - v])
    w = np.where(idx[:, 2] > 5, 1.0, 2.0) * u[:, 1] ** (1 / 3)
    w /= w.sum()
    x = fill_ranks(idx, u, f, d, v)
    return ndtri(x * (1 - eps)), idx, w, size, calibrate(idx, w, size, n), -ndtri(eps)


def solve(w, budget, seed=LAYOUT, detail=False):
    """Return prediction, charge and audit counters. A stopped sweep charges the full cap."""
    budget = int(budget)
    n = max(1, budget // LEVEL)
    setup = SETUP + 110 * n * LINE
    if budget < setup:
        empty = 0.1, 0, (0, 0, 0, 0, 0, 0, 0.1)
        return (*empty, np.empty((0, 8))) if detail else empty
    x, idx, weight, size, f, high = grid(n, seed)
    a = sweep(w, x, idx, high, budget - setup)
    done = np.count_nonzero(a[:, 3])
    value = float((f * a[:, :3]).sum())
    cost = setup + int(a[:, 3].sum())
    if done != len(a):
        cost = int(budget)
        value = value / (f[:done] * size[:done]).sum() if done else 0.1
    plain = weight[:done] @ a[:done, :3].sum(1) / weight[:done].sum() if done else 0.1
    dense, roots, pieces, arcs = map(int, a[:, 4:].sum(0))
    result = value, cost, (done, len(a), dense + setup, roots, pieces, arcs, plain)
    return (*result, a) if detail else result


def estimate(w, budget):
    """A float64 M16,10 weight tuple and an arithmetic cap give (accuracy, operations)."""
    return solve(w, budget)[:2]
