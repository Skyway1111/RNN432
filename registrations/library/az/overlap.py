"""Two active ReLUs with opposite input signs. Column order is positive, then negative."""

from functools import cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import expit, ndtri, zeta

from az import response, tiny
from az.native import F64, I32, INT, kernel

# Native interventions in order. "first" and "second" affect only the indicated Adam input.
MODES = "ordinary remove invert double first second step reverse sham small tie random".split()
CUTS = np.array([-2 * np.log(0.99), np.sqrt(2) * ndtri(0.505)])
FLAGS = ("-march=native", "-ffast-math", "-fopenmp-simd")


def oriented(w):
    a = w[..., :2]
    d = w[..., 8:] - w[..., 6:8]
    return (a[..., 0] * a[..., 1] < 0) & (a * d < 0).all(-1)


def eligible(w):
    if not oriented(w):
        return False
    v = solve(w[None])
    s = np.array([1.0, -1.0])
    return bool(((v["lo"][0] < s) & (s < v["hi"][0])).all())


def solve(w):
    """Gate roots and exact Gaussian masses for oriented networks, including disjoint gates."""
    a = w[:, :2]
    r = w[:, 2:6].reshape(-1, 2, 2)
    e = w[:, 8:] - w[:, 6:8]
    p = a.argmax(1)
    n = 1 - p
    k = np.arange(len(w))
    rows = np.stack([p, n], axis=1)
    t = a[k[:, None], rows]
    z = -(e * a)[k[:, None], rows]
    v = -r[k[:, None, None], rows[:, :, None], rows[:, None, :]] * abs(t[:, None, :]) / t[:, :, None]
    A, B = z.T
    lo, hi = v.transpose(1, 0, 2)
    cut = (A[:, None] * lo + B[:, None] * hi) / (A + B)[:, None]
    overlap = hi >= lo
    left = np.where(overlap, cut, hi)
    right = np.where(overlap, cut, lo)
    true = np.array([1.0, -1.0])

    def f(x):
        return np.arctan(x) / (2 * np.pi)

    tie = (f(right) - f(left)).sum(1)
    harm = ((f(left) - f(true)).clip(min=0) + (f(true) - f(right)).clip(min=0)).sum(1)
    lam = (hi - lo) * ((A * B) / (A + B))[:, None]
    return dict(
        lo=lo,
        hi=hi,
        margin=z,
        cut=cut,
        lambda0=lam,
        overlap=overlap,
        tie=tie,
        harm=harm,
        correct=1 - tie - harm,
        first=1 - harm - (f(np.clip(true, left, right)) - f(left)).sum(1),
    )


def directions(w):
    """Recurrent derivatives for increasing λ at fixed centers, in native column order."""
    p = w[:2].argmax()
    col = np.array([p, 1 - p])
    t = 1 / np.outer(abs(w[8:] - w[6:8]), abs(w[:2]))
    return t, col


def reset(w, rho=0.0):
    t, sender = directions(w)
    z = solve(w[None])
    new = w.copy()
    new[2:6] += ((rho - 1) * t * z["lambda0"][0, np.argsort(sender)]).ravel()
    return new


def formula(a, b, l, h):
    """High-slope pressure and upper bound on its fractional overestimate."""
    if h <= l:
        return np.nan, np.inf
    w = h - l
    x = 3 * zeta(3) / (8 * np.pi * w * w) * (a ** (-3) + b ** (-3))
    tol = (
        15
        * zeta(5)
        / (2 * zeta(3))
        * max(1 / a**2, 1 / b**2, (1 + h * h) / (a * w) ** 2, (1 + l * l) / (b * w) ** 2)
    )
    return x, tol


@cache
def rule(size):
    return leggauss(size)


def moment(a, b, l, h, k=1, rad=np.inf, size=50):
    # In units v=margin and r=|x| * (h-l)*slope/v each outside interval is a strip.
    if h <= l:
        return np.nan
    w = h - l
    x, wt = rule(size)
    r = (1 + x) * 0.5

    def edge(s, d):
        c = np.hypot(r / w, 1 + d * r / w) / s
        high = np.minimum(60, rad / c)
        v = r[:, None] * high
        J = np.sum((v ** (k + 1) * expit(-v) ** k * np.exp(-0.5 * (v * c) ** 2)) * wt[:, None], axis=0) * high / 2
        return np.dot(r**k * wt * 0.5, J) / (2 * np.pi * s ** (k + 2) * w ** (k + 1))

    return edge(a, l) + edge(b, -h)


def scalar(s, age, stops, scheme="sat"):
    """Recovery from zero width at fixed slopes, centers and Adam denominator."""
    w, _, v = s
    q = solve(w[None])
    c = q["cut"][0]
    A, B = q["margin"][0]
    T, order = directions(w)
    T = T[:, order]
    v = v[2:6].reshape(2, 2)[:, order]
    v = v / (1 - 0.999**age)
    tt = (T * T).sum(0)
    p = np.sum(T * T / (np.sqrt(v) + 1.0e-8), 0) / (tt * tt)
    K = (3 * zeta(3) / (8 * np.pi)) * (B * B / A + A * A / B) / (A + B) ** 2
    F = np.log(2) / (2 * np.pi * (1 + c * c)) * (1 / A + 1 / B)
    L = K / F
    tau = np.cumsum(response.rates(2, age, max(stops)))[np.array(stops) - 1, None] * p
    if scheme not in ("linear", "cube", "sat"):
        raise ValueError(scheme)
    if scheme == "linear":
        h = F * tau
    elif scheme == "cube":
        h = (3 * K * tau) ** (1 / 3)
    else:
        h = 2 * np.sqrt(L) * np.sinh(np.arcsinh(1.5 * K * tau / L**1.5) / 3)
    return h * (1 / A + 1 / B)


def advance(age, state, modes, x, count):
    """Advance the gradient interventions in-place using x[steps, 2, 1024]."""
    modes = np.ascontiguousarray(modes, np.int32)
    count = np.ascontiguousarray(count, np.int32)
    if x.shape != (len(x), 2, 1024) or state.shape != (len(modes), 3, 10) or count.shape != (len(x),):
        raise ValueError("incompatible state or batch")
    if modes.ndim != 1 or min(modes) < 0 or max(modes) >= len(MODES):
        raise ValueError("unknown intervention")
    f = kernel(__file__, "step", (INT, INT, INT, F64, F64, I32, I32, F64, F64), *FLAGS)
    z = np.empty((len(x), len(state), 10))
    f(age, len(x), len(modes), x, state, modes, count, CUTS, z)
    if not np.isfinite(z).all():
        raise FloatingPointError("nonfinite path")
    return z


def checkpoints(seed, ages):
    """Train one network from its ARC initialization. Retain both Adam moments."""
    rng = np.random.default_rng([seed, 0])
    state = np.zeros((1, 3, 10))
    state[0, 0] = tiny.initial(seed)
    t = 0
    for age in ages:
        if age <= t:
            raise ValueError("expected strictly increasing ages")
        while t < age:
            n = min(age - t, 512)
            advance(t, state, [0], rng.normal(size=(n, 2, 1024)), np.zeros(n, np.int32))
            t += n
        yield state[0].copy()


def planes(w, s):
    a = w[:, :2]
    R = w[:, 2:6].reshape(-1, 2, 2)
    d = w[:, 8:] - w[:, 6:8]
    v = (R @ (a * s).clip(0)[:, :, None])[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = -(d * v).sum(1) / (d * a).sum(1)
        roots = np.arctan(np.column_stack([-v / a, q]))
    return a, v, d, np.nan_to_num(roots)


def mass(w, r):
    """Exact tie, wrong, default error, two disagreements and correct mass vs reference r."""
    out = np.zeros((len(w), 6))
    for s in [-1.0, 1.0]:
        a, b, d, u = planes(w, s)
        A, B, D, U = planes(r, s)
        bounds = np.tile([-np.pi / 2, np.arctan(s), np.pi / 2], (len(w), 1))
        t = np.sort(np.c_[bounds, u, U], axis=1)
        y = np.tan(0.5 * (t[:, 1:] + t[:, :-1]))
        p = np.diff(t) / (2 * np.pi)

        def win(x, v, f):
            return np.sign(((x[:, None] * y[:, :, None] + v[:, None]).clip(0) * f[:, None]).sum(2))

        z = win(a, b, d)
        q = win(A, B, D)
        h = y < s
        for k, mask in enumerate(
            [z == 0, ((z > 0) != h) & (z != 0), (z > 0) != h, (z > 0) != (q > 0), z != q, ((z > 0) == h) & (z != 0)]
        ):
            out[:, k] += (p * mask).sum(1)
    return out


def widths(w, cap):
    """Clip only after computing the signed width. Charge lost orientation its worst value."""
    u = w.reshape(-1, 10)
    good = oriented(u)
    d = np.full((len(u), 2), -float(cap))
    z = solve(u[good])
    d[good] = (z["hi"] - z["lo"]).clip(-cap, cap)
    return d.reshape(*w.shape[:-1], 2)


def pressure(w, second=False):
    z = solve(w[None])
    a, b = z["margin"][0]
    out = []
    for s, l, h in zip([1, -1], z["lo"][0], z["hi"][0]):
        if not l <= s <= h:
            raise ValueError("target falls outside active gates")
        value, bound = formula(a, b, l, h)
        first = moment(a, b, l, h)
        small = moment(a, b, l, h, rad=np.sqrt(CUTS[0]))
        if second:
            out.append((value, bound, first, moment(a, b, l, h, 2), small))
        else:
            out.append((value, first, small))
    return np.array(out)
