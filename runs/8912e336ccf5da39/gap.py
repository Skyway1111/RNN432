"""Weight-only second-argmax accuracy by integration from competing ties.

estimate(w, budget) returns (accuracy, charged operations). CPU, C++17, NumPy, SciPy.
"""

import ctypes as ct
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import betaincinv, ndtri

ROOT = Path(__file__).resolve().parent
BUDGETS = (900000, 1800000, 3600000, 7200000)
SEED = 2071008
GEOMETRY = 850
PRIMARY, NO_SPLIT, SECANT, DENSE, FROZEN, LEGACY = 0, 1, 2, 3, 4, 5
COUNTERS = (
    "ops",
    "won",
    "watch",
    "cutoff_loss",
    "cutoff_watch",
    "k1",
    "k2",
    "k3",
    "steps",
    "rechecks",
    "faces",
    "exceptions",
    "impulse_steps",
    "second_inputs",
    "setup",
    "split_ops",
    "splits",
    "scan_ops",
    "candidates",
    "skipped",
)


@cache
def lib():
    path = ROOT / ".cache/libgap.so"
    if not path.exists() or (ROOT / "gap.cc").stat().st_mtime_ns > path.stat().st_mtime_ns:
        subprocess.run(["make", "-s", ".cache/libgap.so"], cwd=ROOT, check=True)
    fun = ct.CDLL(str(path)).solve
    ptr = ct.c_void_p
    fun.argtypes = [ptr, ptr, ct.c_int, ptr, ct.c_int, ct.c_int, ct.c_int, ptr, ptr]
    fun.restype = ct.c_double
    return fun


def pack(w):
    a, r, o = map(np.asarray, w)
    if a.shape != (16,) or r.shape != (16, 16) or o.shape != (10, 16):
        raise ValueError("expected input, recurrent, readout weights of M16,10")
    return np.concatenate([a, r.T.ravel(), o.ravel()]).astype(np.float64, copy=False)


def roles(m, rng):
    """Each ordered maximum/runner-up pair occurs m times across the two sides."""
    order = rng.permutation(10)
    h = np.zeros((10, 10), int)
    for l in np.resize(rng.permutation(9), 3 * m):
        for z in range(5):
            a = order[(l - z) % 9]
            b = order[9 if z == 0 else (l + z) % 9]
            h[a, b] += 1
            h[b, a] += 1
    up = np.repeat(np.column_stack(np.triu_indices(10, 1)), h[np.triu_indices(10, 1)], axis=0)
    lower = []
    for p in range(10):
        counts = m * (np.arange(10) != p) - h[p]
        ring = rng.permutation(np.flatnonzero(np.arange(10) != p))
        n = counts[ring].min() // 2
        for j in range(n):
            lower.append(np.column_stack([ring, np.roll(ring, j % 4 + 1), np.full(9, p)]))
        counts[ring] -= 2 * n
        v = rng.permutation(np.repeat(np.arange(10), counts)).reshape(-1, 2)
        for j in np.flatnonzero(v[:, 0] == v[:, 1]):
            if v[j, 0] == v[j, 1]:
                r = rng.choice(np.flatnonzero((v != v[j, 0]).all(1)))
                v[j, 0], v[r, 1] = v[r, 1], v[j, 0]
        lower.append(np.column_stack([v, np.full(len(v), p)]))
    free = np.arange(8)
    j = free + (free >= up[:, :1]) + (free >= up[:, 1:2] - 1)
    base = np.r_[0, np.cumsum(h[np.triu_indices(10, 1)])[:-1]]
    r, c = np.triu_indices(10, 1)
    j0 = np.repeat(rng.integers(8, size=45) - base, h[r, c])
    upper = np.column_stack([up, j[np.arange(len(j)), (j0 + np.arange(len(j))) % 8]])
    return np.concatenate([*lower, upper])


def nodes(m, seed):
    """Third-order marginal cubature. Reduce dependence on the three special slots."""
    rng = np.random.default_rng(seed)
    pos = roles(m, rng)
    n = len(pos)
    upper = (np.arange(n) >= 30 * m).astype(int)
    valid = np.ones((n, 10), bool)
    valid[np.arange(n)[:, None], pos] = False
    free = np.nonzero(valid)[1].reshape(-1, 7)
    perm = np.take_along_axis(free, np.argsort(rng.random((n, 7)), axis=1), axis=1)
    pos = np.column_stack([pos, perm])
    u = np.empty((n, 9))
    for side in [0, 1]:
        rows = np.flatnonzero(upper == side)
        a, b, c = pos[rows, :3].T
        size = len(rows)
        nodes = 0.5 + (np.arange(size) - (size - 1) / 2) / np.sqrt(size**2 - 1)
        count = np.maximum(1, np.bincount(c, minlength=10))
        for j in range(9):
            y = rng.permutation(nodes)
            if j < 3:
                z = ndtri(y)
                for _ in range(2):
                    w = (np.bincount(a, z, 10) + np.bincount(b, z, 10)) * (5.0 / size)
                    v = np.bincount(c, z, 10) / count
                    z -= 0.6 * (w[a] + w[b] + v[c])
                y = nodes[z.argsort().argsort()]
            u[rows, j] = y
    ix = rng.permutation(n)
    return pos[ix], u[ix], upper[ix]


def rule(knots, threshold=0.02):
    d = np.r_[0.0, knots]
    return np.r_[d, np.exp(-3 * d), threshold]


@cache
def geometry(m, seed=SEED):
    pos, u, upper = nodes(m, seed)
    # T, excess, fourth, and six independent CDF coordinates below fourth.
    tail = 1 - betaincinv(8.0, 3.0, u[:, 0])
    p = tail * np.where(upper, np.sqrt(u[:, 1]), u[:, 1])
    q = np.where(upper, p, tail)
    fourth = (1 - tail[:, None]) * u[:, 2:3] ** (1 / 7)
    low = np.column_stack([fourth, fourth * u[:, 3:]])
    x = np.empty((len(u), 10))
    x[np.arange(len(u))[:, None], pos] = np.column_stack(
        [-ndtri(q), -ndtri(q), -ndtri(np.where(upper, tail, p)), ndtri(low)]
    )
    spec = np.stack([rule((0.07, 0.24, 0.67)), rule((0.04, 0.17, 0.65))])
    end = spec[upper, 1:4]
    start = spec[upper, :3]
    xp = -ndtri(p[:, None] * np.exp(-2 * end))
    xq = -ndtri(q[:, None] * np.exp(-end))

    # Fractional-linear progress pinned by the physical gap at the midpoint.
    second = -ndtri(q[:, None] * np.exp(-0.5 * (start + end)))
    first = -ndtri(p[:, None] * np.exp(-(start + end)))
    mid = np.where(upper[:, None], first - second, second)
    right = np.where(upper[:, None], xp - xq, xq)
    left = np.column_stack([np.where(upper, 0, -ndtri(q)), right[:, :-1]])
    bend = (mid - left) / (right - mid)
    f = np.column_stack([x, pos[:, :3], upper, np.full(len(x), 1 / len(x)), xp, xq, bend])
    return f, spec


def multiplicity(budget):
    if not 400_000 <= budget <= 100_000_000:
        raise ValueError("supported budgets: 400K through 100M operations")
    return int((budget - 50_000) / 380_000 + 0.5)


def predict(w, f, spec, budget, mode=PRIMARY, probs=False):
    stats = np.zeros(len(COUNTERS), np.int32)
    pred = np.empty(2 * len(f)) if probs else None
    assert f.shape == (len(f), 24) and spec.shape == (2, 9) and w.shape == (432,)
    assert all(x.dtype == np.float64 and x.flags.c_contiguous for x in (w, f, spec))
    y = lib()(
        w.ctypes.data,
        f.ctypes.data,
        len(f),
        spec.ctypes.data,
        mode,
        int(budget),
        GEOMETRY,
        stats.ctypes.data,
        pred.ctypes.data if probs else None,
    )
    if not (0 <= stats[0] <= budget and -0.00000001 <= y <= 1.00000001):
        raise ArithmeticError((y, stats))
    return y, stats, pred


def estimate(w, budget):
    y, counts, _ = predict(pack(w), *geometry(multiplicity(budget)), budget)
    return float(np.clip(y, 0.0, 1.0)), int(counts[0])
