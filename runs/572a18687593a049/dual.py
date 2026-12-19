"""Population CE bracket for arbitrary additive logits. See proof.txt."""

from fractions import Fraction as F
from math import factorial, isqrt

import numpy as np

B = 128
U = 1 << B
PAD = 1 << (B - 75)
# Beta product bounds the Fourier tail, independently of the contour argument.
ERR = F(4 * factorial(50), 50**50)
A = sum((-1) ** (j + 1) * F(1, j * 8**j) for j in range(1, 31))
LO, HI = A / (1 + ERR), (A + F(1, 31 * 8**31)) / (1 - ERR)


def curve(n, t):
    """Quantile v of the posterior, target CDF H, and slope h, all rational."""
    d = n - 2
    b = F(d, d + 1) if t == 1 else (1 - t**d) / (1 - t ** (d + 1))
    a = t * b

    def cdf(x):
        return (n - (n - 1) * x) * x ** (n - 1)

    return 1 + a - b, cdf(a) + 1 - cdf(b), n * (n - 1) * (1 - b) * b**d


def knots(n, m):
    return [F(m + 31 * j, 32 * m) ** (4 if n == 3 else 1) for j in range(m + 1)]


def design(n, m, pressure):
    """Cell targets below the supporting lines of H. Only the knots enter the proof."""
    ts = knots(n, m)
    v, H, _ = map(list, zip(*(curve(n, t) for t in ts)))
    cap = H.copy()
    for i, t in enumerate(ts[1:]):
        x, y, z = curve(n, (t + ts[i]) / 2 if i + 1 < m else F(1))
        for j in (i, i + 1):
            cap[j] = min(cap[j], y + z * (v[j] - x))
    assert cap[0] >= v[0] ** n and cap[-1] == 1
    # Leave slack above the fitted CDF, and put no utility in the bottom cell.
    ratio = (1 - v[0] ** n) / (1 - H[0])
    C = [v[0] ** n] + [1 - ratio * (1 - b) - pressure * p * (1 - p) for p, b in zip(H[1:], cap[1:])]
    widths = [b - a for a, b in zip(v, v[1:])]
    target = [b - a for a, b in zip(C, C[1:])]
    assert min(widths) > 0 and min(target) > 0
    return v[0], widths, H, cap, target


def fit(n, first, widths, target):
    """Float search. An inaccurate solution may fail the exact test but cannot pass falsely."""
    p, y = (np.array(a, float) for a in (widths, target))
    g = y / p
    for step in range(200):
        g /= g.max()
        t = np.exp(np.arange(-42, np.log(60 / g.min()), 0.24))
        u = t[:, None] * g
        e = np.exp(-u)
        mass = (float(first) + e @ p) ** (n - 1)
        q = n * 0.24 * p * ((u * e).T @ mass)
        if np.max(abs(y / q - 1)) < 1e-13:
            break
        g *= y / q
    return [round(float(x)) for x in (g / g.min() * 2**48)], step, np.max(abs(y / q - 1))


def exp_bounds(x):
    """x/U underestimates the argument by at most 2/U."""
    if x >= 96 * U:
        return 0, 1
    y = x >> 22
    a = U
    for k in range(5, 0, -1):
        a = U - ((a * y >> B) // k)
    for _ in range(22):
        a = (a * a) >> B
    return max(0, a - PAD), min(U, a + PAD)


def log_bounds(g):
    a = U * g
    for _ in range(67):
        a = isqrt(a * U)
    return ((a - U) * U // a << 67), ((a + 2 - U) << 67)


def floor(p):
    return p.numerator * U // p.denominator


def laplace(n, first, w, wu, g):
    """Lower selected masses and both bounds on E log max(1,T), U-scaled."""
    assert len(g) == len(w) == len(wu) and all(type(x) is int and x > 0 for x in g)
    gmax = max(g)
    b = gmax.bit_length()
    p, p0 = floor(first), floor(first**n)
    assert sum(w) + p <= U <= sum(wu) + p + 1
    sn = (n - 1) * B
    sq = (n - 2) * B
    q = [0] * len(g)
    low = high = 0
    # All omitted lower-tail terms sum to <= 9*2^-78; upper tail <= 2^-127.
    j = 0
    while n * gmax * 2**78 * 8**j > 9**j:
        j += 1
    r, s = 8**j, 9**j
    count = 0
    while r < 128 * s:
        count += 1
        node = (r << (B + b)) // s
        x = [node * a >> b for a in g]
        left, right = zip(*(exp_bounds(y) for y in x))
        ml = p + (sum(a * c for a, c in zip(w, left)) >> B)
        mu = min(U, p + 2 + (sum(a * c for a, c in zip(wu, right)) >> B))
        l, u = exp_bounds(node >> b)
        low += max(0, l + (p0 * (U - l) >> B) - (mu**n >> sn) - 1)
        high += u + ((p0 + 1) * (U - u) >> B) + 1 - (ml**n >> sn)
        v = n * (ml ** (n - 1) >> sq)
        for i, (a, c, y) in enumerate(zip(w, left, x)):
            if c:
                q[i] += a * c * y * v >> (3 * B)
        r *= 9
        s *= 8
    high += 9 * (U >> 78) + 2
    return [floor(LO * z / U) for z in q], floor(LO * low / U), floor(HI * high / U) + 1, count


def entropy(n, first, w, wu, g):
    q, lower, upper, count = laplace(n, first, w, wu, g)
    log = [log_bounds(x) for x in g]
    # Entropy of the auxiliary law, including the fallback (zero entropy).
    top = max(b for a, b in log)
    cost = top * (U - floor(first**n)) - sum(a * (top - b) for a, (_, b) in zip(q, log))
    lo = F(U * lower - cost, U * U)
    return q, lo, upper, count, log


def bracket(n, m, pressure=F(1, 10**10), verbose=True):
    first, w, H, cap, y = design(n, m, pressure)
    g, step, res = fit(n, first, w, y)
    wl = list(map(floor, w))
    q, lo, upper, count, log = entropy(n, first, wl, [a + 1 for a in wl], g)
    # On every cell both endpoints of C are below one tangent to H.
    rem, slack = U, []
    for i in reversed(range(m)):
        if i != m - 1:
            slack.append(floor(cap[i + 1]) - rem)
        rem -= q[i]
    if verbose:
        print(
            "fit n m steps max_rel_res bits nodes min_slack mass_deficit",
            n,
            m,
            step,
            res,
            max(g).bit_length(),
            count,
            min(slack) / U,
            rem / U - float(first**n),
        )
    assert min(slack) >= 0, "auxiliary law has not been proved to dominate"
    assert rem >= floor(first**n)
    # Attained CE upper using g=1 in the zero cell.
    pen = sum(floor(b - a) * l for a, b, (l, _) in zip(H, H[1:], log))
    up = F(U * upper - pen, U * U) + F(n, min(g)) + first**n * log_bounds(n)[1] / U
    assert lo <= up
    if verbose:
        print(
            "CE rigorous outward n m floor ceiling width",
            n,
            m,
            (lo * 10**12 // 1) / 10**12,
            -(-up * 10**12 // 1) / 10**12,
            float(up - lo),
        )
    return lo, up, (first, w, H, g)
