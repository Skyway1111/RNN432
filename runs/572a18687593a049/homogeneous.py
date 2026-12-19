"""Rigorous CE lower bound when every additive logit difference is 1-homogeneous."""

from functools import cache
from fractions import Fraction as F
from itertools import product
from math import exp, isqrt

from dual import U, B, entropy

D = 1 << 12


def atan(x):
    return sum((-1) ** j * F(1, (2 * j + 1) * x ** (2 * j + 1)) for j in range(28))


pi = 16 * atan(5) - 4 * atan(239)
eps = F(16, 57 * 5**57)
c0 = isqrt(U * U // (2 * (pi + eps)))
c1 = isqrt(U * U // (2 * (pi - eps))) + 1


@cache
def normal(i):
    """Fixed point bounds on Phi and density on the nonnegative integration grid."""
    assert 0 <= i <= 6 * D + 8
    w = i * i
    u = v = f = g = 0
    # Alternating even truncation degree 80, odd truncation degree 81 in x^2.
    for j in range(81, -1, -1):
        r = 2 * D * D * (j + 1)
        u, v = U // (2 * j + 1) - 1 - w * v // r, U // (2 * j + 1) + 1 - w * u // r
        f, g = U - 1 - w * g // r, U - w * f // r
        if j == 81:
            u = f = 0
    return (U // 2 + c0 * i * u // (U * D), U // 2 + 1 + c1 * i * v // (U * D)), (c0 * f // U, 1 + c1 * g // U)


@cache
def target(n):
    """Integrate survival probabilities for the positive and negative parts of the runner-up."""

    def order(a):
        return a ** (n - 1) * (n * U - (n - 1) * a) >> (B * (n - 1))

    zl = zh = yl = yh = 0
    for i in range(5 * D + 1):
        (l, h), (_, tail) = normal(i)
        if i:
            zl += U - order(h) - 1
            yl += order(U - h)
        if i < 5 * D:
            zh += U - order(l)
            yh += order(U - l) + 1
    tail -= 5 * (U - h)
    return (zl // D, zh // D + 1 + n * tail), (yl // D, yh // D + 1 + n * tail)


def bins(divisions):
    nodes = [normal(i) for i in range(0, 5 * D + 1, D // divisions)] + [((U, U), (0, 0))]
    for ((xl, xh), (dl, dh)), ((yl, yh), (el, eh)) in zip(nodes, nodes[1:]):
        p, q = yl - xh, yh - xl
        a, b = (dl - eh) * U // q, (dh - el) * U // p + 1
        assert 0 < p <= q and 0 < a <= b
        yield p, q, a, b


def witness(n, slopes, divs):
    weights, wl, wh, parts = [], [], [], []
    for rate, steps in zip(slopes, divs):
        start = len(wl)
        mu = []
        for l, h, x, y in bins(steps):
            g = round(exp(128 + rate * x / U))
            weights.append(g)
            wl.append(l)
            wh.append(h)
            mu.append((x, y))
        parts.append((start, len(wl), mu))
    q, lo, upper, _, log = entropy(n, F(0), wl, wh, weights)
    rem = U - sum(q)
    assert rem >= 0
    err, ce, moments = F(0), F(upper, U) - 128, []
    for (start, end, mu), rate, steps, (l, h) in zip(parts, slopes, divs, target(n)):
        low = sum(v * x for v, (x, y) in zip(q[start:end], mu))
        high = sum(v * y for v, (x, y) in zip(q[start:end], mu)) + rem * mu[-1][1]
        moments.append((low // U, high // U + 1))
        for (x, y), (a, b) in zip(mu, log[start:end]):
            err = max(err, (128 * U + max(rate * x, rate * y) - a) / U, (b - 128 * U - min(rate * x, rate * y)) / U)
        variance = F(1, 8 * steps**2) + F(2 * normal(5 * D)[1][1], 125 * U)
        ce += rate**2 * n * variance / 4 - min(rate * l, rate * h) / U
    print(
        "witness",
        *(float(v) for v in slopes),
        "entropy lower",
        float(lo),
        "selected moment intervals",
        *(v / U for part in moments for v in part),
        "risk upper",
        float(ce + err),
    )
    return moments, lo, ce + err


def certify_signs(n, upper):
    c = 2 * c0
    assert c / U > 0.79
    if n == 3:
        assert sum(h for _, h in target(n)) < c
        return
    step = D // 16
    gap = sum(
        10 * (U - normal(j + step)[0][1]) * (normal(j)[0][0] ** 9 - (U // 2) ** 9) for j in range(0, 4 * D, step)
    )
    gap = F(gap, 16 * U**10)
    pos, neg = target(n)
    assert pos[0] > 2 * c1 and 4 * gap > upper
    neg_min = (F(1, 1024) + F(10, 512) * (F(normal(D)[0][0], U) - F(1, 2)) * F(9, 64)) * c
    assert neg_min > neg[1]
    print("n10 gap, E- lower if b>=0", float(gap), float(neg_min / U))


def certify(n, divs=None):
    truth = target(n)
    print("target n E+ E- brackets", n, *(v / U for part in truth for v in part))
    slopes = [
        [F(v, 10000) for v in pair]
        for pair in ([(-15100, -15050)] * 2 if n == 3 else [(7630, 7660), (-193000, -191000)])
    ]
    divs = divs or ((64, 64) if n == 3 else (64, 256))
    rows = []
    for signs in product((0, 1), repeat=2):
        s = [pair[j] for j, pair in zip(signs, slopes)]
        moments, lo, hi = witness(n, s, divs)
        for j, (a, b), (x, y) in zip(signs, truth, moments):
            assert x > b if j else y < a, "target moment not enclosed"
        rows.append((lo, hi))
    lower, upper = (min(a) for a in zip(*rows))
    assert lower <= upper
    certify_signs(n, upper)
    print(
        "homogeneous rigorous n divs floor ceiling",
        n,
        *divs,
        (lower * 10**10 // 1) / 1e10,
        -(-upper * 10**10 // 1) / 1e10,
    )
    return lower, upper
