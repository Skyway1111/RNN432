"""Additive and interactive controls. Seeds index training starts, times count updates."""

from fractions import Fraction as F
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import ndtr

from dual import knots

STEPS = (0,) + tuple(1 << j for j in range(10, 21))
PATH = Path(__file__).resolve().parents[2] / "data"


def nets(n, steps=STEPS):
    with np.load(PATH / ("small.npz" if n == 3 else "checkpoints.npz")) as f:
        return {
            (s, t): tuple(f[f"s{s}.{1024 * t}.{a}"] for a in ("Wi", "Wh", "Wo")) for s in range(5) for t in steps
        }


def forward(x, w):
    a, R, V = w
    out = np.empty_like(x)
    for start in range(0, len(x), 2048):
        batch = x[start : start + 2048]
        h = np.maximum(batch[:, :1] * a, 0)
        for u in batch[:, 1:].T:
            h = h @ R.T
            h += u[:, None] * a
            np.maximum(h, 0, out=h)
        out[start : start + len(h)] = h @ V.T
    return out


def center(x):
    return x - x.mean(1, keepdims=True)


def benchmarks(n):
    return {
        "scalar": F(n - 2, n - 1) ** (n - 2),
        "group": exact_asym(n),
        "powers": exact_tilt(n),
        "all_additive": F(3, 4),
    }


def parity_cap(n):
    return (3 + (1 - F(2, n - 1)) ** (n - 2)) / 4


def exact_asym(n, a=None, r=None):
    """Partition size a promoted on K=0. Threshold r need not be optimal."""
    a = n // 2 if a is None else a
    b = n - a
    r = F(n - 2, n - 1) if r is None else r
    p = 1 - r

    def integral(i, j):
        return sum(comb(j, k) * (-p) ** k / (i + k + 1) for k in range(j + 1))

    empty = r**n * a * b / (n * (n - 1))
    one = (n - 1) * p * r ** (n - 1)
    many = b * p * p * ((b - 1) * r ** (b - 2) * integral(b - 1, a) + a * r ** (b - 1) * integral(b, a - 1))
    return empty + one + many


def count_check(n, a, r):
    """Independent count by H/L bits in decreasing S order and best eligible slot."""
    b, p = n - a, 1 - r
    total = F()
    for code in range(2**n):
        high = [i for i in range(n) if (code >> i) & 1]
        low = [i for i in range(n) if not (code >> i) & 1]
        k = len(high)
        ans = (low[::-1] + high)[-2]
        keep = a if not k else (n if k == 1 else b)
        total += p**k * r ** (n - k) * comb(n - 1 - ans, keep - 1) / comb(n, keep)
    return total


def tent(u):
    n = u.shape[1]
    return np.minimum(u * ((n - 1) / (n - 2)), (1 - u) * (n - 1))


def asym(u, a=None, r=None):
    n = u.shape[1]
    r = (n - 2) / (n - 1) if r is None else r
    z = np.minimum(u / r, (1 - u) / (1 - r))
    z[:, : n // 2 if a is None else a] += 2 * (1 - (u > r).sum(1, keepdims=True))
    return z


def tilt_params(n):
    return (F(13, 20), F(7, 26), 1) if n == 3 else (F(32, 35), F(41, 50), 7)


def tilted(u):
    n = u.shape[1]
    r, c, d = tilt_params(n)
    r, c = float(r), float(c)
    high = u > r
    z = np.where(high, c * ((1 - u) / (1 - r)) ** (1 / d), u / r)
    z[:, : n // 2] *= ~high[:, : n // 2]
    z[:, : n // 2] += 2 * (1 - high.sum(1, keepdims=True))
    return z


def exact_tilt(n):
    r, c, d = tilt_params(n)
    p, a, b = 1 - r, n // 2, n - n // 2

    def moment(k, j):
        return sum(comb(j, l) * (-p) ** l * d / (d * (2 + l) + k) for l in range(j + 1))

    empty = r**n * a * b / (n * (n - 1))
    one = p * r ** (n - 1) * (n - b * c ** (n - 1) * d / (d + n - 1))
    many = (
        b
        * p
        * p
        * ((b - 1) * (r * c) ** (b - 2) * moment(b - 2, a) + a * (r * c) ** (b - 1) * moment(b - 1, a - 1))
    )
    return empty + one + many


def anova(u):
    """Degree 1 and 2 Hoeffding components of the one-hot label, in O(n log n)."""
    n, L = u.shape[1], u.shape[1] - 2
    idx = u.argsort(1)
    v = np.take_along_axis(u, idx, 1)
    j = np.arange(n)
    A = n * center((1 - v) * v**L)
    B = v**L
    C = L * (1 - v) * v ** (L - 1)
    other = B.cumsum(1) - B + C[:, ::-1].cumsum(1)[:, ::-1] - C
    pair = center(((L + 1) * (j * C + (n - 1 - j) * B) + other) / L)
    inv = idx.argsort(1)
    return tuple(np.take_along_axis(z, inv, 1) for z in (A, pair - (n - 1) * A))


def dual_score(u, cell, n=None):
    _, widths, _, g = cell
    n = n or u.shape[1]
    # Invert v=1+a-b numerically only for panel scoring. The proof uses exact t.
    m = len(widths)
    t = np.asarray(knots(n, m)[:-1], float)
    b = (1 - t ** (n - 2)) / (1 - t ** (n - 1))
    cuts = (1 - b) * b ** (n - 2)
    k = np.searchsorted(cuts, (1 - u) * u ** (n - 2))
    return np.log(np.array([1] + g, float))[k]


def metrics(z, y):
    rows = np.arange(len(z))
    a = z.max(1)
    loss = a - z[rows, y] + np.log(np.exp(z - a[:, None]).sum(1))
    return loss, (z.argmax(1) == y).astype(float)


def scale(z, y):
    """Nonnegative inverse temperature minimizing empirical CE."""
    d = z - z.max(1, keepdims=True)
    obs = d[np.arange(len(z)), y].mean()
    if d.mean() >= obs:
        return 0.0

    def deriv(t):
        e = np.exp(d * t)
        return ((e * d).sum(1) / e.sum(1)).mean() - obs

    t = 1.0 / max(1.0, -obs)
    while deriv(t) < 0:
        t *= 2
        assert t < 1e8
    return brentq(deriv, 0.0, t, xtol=1e-13)


def fit_two(features, y):
    x, w = features

    def fg(ab):
        z = ab[0] * x + ab[1] * w
        loss = metrics(z, y)[0].mean()
        e = np.exp(z - z.max(1, keepdims=True))
        e /= e.sum(1, keepdims=True)
        e[np.arange(len(z)), y] -= 1
        return loss, np.array([(e * x).sum(), (e * w).sum()]) / len(z)

    fit = minimize(fg, [0.0, 0.0], jac=True, method="BFGS", options={"gtol": 1e-10})
    assert abs(fit.jac).max() < 1e-7
    return fit.x


def controls(x, cell):
    u = ndtr(x)
    A, D = anova(u)
    post = (u.shape[1] - 1) * (1 - u) * u ** (u.shape[1] - 2)
    return {
        "uniform": np.zeros_like(x),
        "affine": x,
        "homog": (x, abs(x)),
        "post": post,
        "logpost": np.log(post),
        "tent": tent(u),
        "asym": asym(u),
        "tilt": tilted(u),
        "dual": dual_score(u, cell),
        "D2": D,
        "A+D2": A + D,
        "fitAD": (A, D),
    }


def stat(x):
    return np.array([np.mean(x), np.std(x, ddof=1) / np.sqrt(len(x))])
