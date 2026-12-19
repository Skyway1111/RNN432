"""Independent arithmetic, probabilities, calibrated optimum and forward checks."""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from random import Random

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre, ndtr

from az import additive as old

import dual
from homogeneous import normal, U, D as GRID
from scores import STEPS, benchmarks, parity_cap, anova, exact_asym, count_check, forward, stat


def dec(q):
    return D(q.numerator) / q.denominator


def ranges():
    rng = Random(872999)
    for bits, cut, fun, pad in ((160, 128, old._exp, 1), (dual.B, 96, dual.exp_bounds, 2)):
        unit = 1 << bits
        points = [j * unit // 16 for j in range(16 * cut + 1)] + [cut * unit - 1, cut * unit + 1, 1]
        points += [rng.randrange(cut * unit) for _ in range(2048)]
        for z in points:
            a, b = fun(z)
            assert a <= unit * (-D(z + pad) / unit).exp() <= unit * (-D(z) / unit).exp() <= b
        print("exp bits input-cell checks", bits, len(points))
    for j in range(1, 241):
        for x in (2**j - 1, 2**j, 2**j + 1, rng.randrange(1, 2**j)):
            truth = D(x).ln()
            a, b = dual.log_bounds(x)
            assert a <= U * truth <= b
            assert truth * (1 << 160) <= old._log_upper(x)
    c = D("0.39894228040143267793994605993438186847585863116493465766592582967065792589930183")
    for i in [*range(0, 5 * GRID, 37), 5 * GRID]:
        (l, h), (a, b) = normal(i)
        x = D(i) / GRID
        s = t = x
        for k in range(1, 160):
            s = -s * x * x / (2 * k)
            t += s / (2 * k + 1)
        assert l <= (D(".5") + c * t) * U <= h and a <= c * (-x * x / 2).exp() * U <= b
    print("log upper/both, Phi and density enclosures passed, Decimal precision 110")


def old_check(n, m, extreme):
    if extreme:
        g = [0 if not b else 1 + 2 ** ((53 * i + 17) % 171) for i, b in enumerate(old.counts(n, m))]
    else:
        g = old.candidate(n, m)
    C = comb(m, n)
    count = [0] * m
    mass = [F()] * m
    loss = D(0)
    # Independent brute-force ordered-by-value subsets.
    for A in combinations(range(m), n):
        T = sum(g[i] for i in A)
        count[A[-2]] += 1
        loss += (D(T) / g[A[-2]]).ln() / C
        for i in A:
            mass[i] += F(g[i], C * T)
    assert count == old.counts(n, m)
    spread = sum(abs(a - F(b, C)) for a, b in zip(mass, count)) / 2
    opt, low, delta = old.certify(n, g)
    assert opt <= low and dec(low) <= loss and spread <= delta
    print(
        "pool n m extreme candidate gap / L1half upper slack",
        n,
        m,
        int(extreme),
        float(loss - dec(low)),
        float(delta - spread),
    )


def iid_check(n, g):
    """Exact iid enumeration, including all-zero outcomes."""
    w = [F(1, 3), F(1, 2), F(1, 6)]
    wl = list(map(dual.floor, w[1:]))
    q, ent, _, _, _ = dual.entropy(n, w[0], wl, [v + 1 for v in wl], g)
    lower, upper = dual.laplace(n, w[0], wl, [v + 1 for v in wl], g)[1:3]
    mass = [F(), F()]
    logs = {}
    for A in product(range(3), repeat=n):
        z = [A.count(j) for j in range(3)]
        p = w[0] ** z[0] * w[1] ** z[1] * w[2] ** z[2]
        T = z[1] * g[0] + z[2] * g[1]
        if T:
            logs[T] = logs.get(T, F()) + p
            for i in (0, 1):
                mass[i] += p * F(z[i + 1] * g[i], T)
    L = sum(dec(p) * D(t).ln() for t, p in logs.items())
    H = L - sum(dec(p) * D(v).ln() for p, v in zip(mass, g))
    assert all(a <= b * U for a, b in zip(q, mass))
    assert lower <= L * U <= upper and dec(ent) <= H
    print("iid exact n g log gap upper, entropy slack", n, g, (upper - lower) / U, float(H - dec(ent)))


def arithmetic(large=True):
    with localcontext() as ctx:
        ctx.prec = 110
        ranges()
        for n, m in ((2, 2), (2, 6), (3, 4), (3, 9), (4, 8), (5, 5), (10, 12)):
            for extreme in (False, True):
                old_check(n, m, extreme)
        for n, g in [(3, [1, 1]), (4, [3, 49]), (10, [2**85 + 15, 2])]:
            iid_check(n, g)
    x = np.arange(24).reshape(3, 8)
    for n in range(2, 9):
        exc = old._excluding(x, n)
        for i in range(8):
            a = np.delete(x, i, axis=1)
            ref = sum(a[:, j].prod(1) for j in combinations(range(7), n - 1))
            np.testing.assert_array_equal(exc[:, i], ref)
    for n, bad in [(1, [0, 1]), (4, [0]), (3, [0, 0, 0]), (3, [1, 1, 1]), (2, [1.0, 0]), (3, [0, -1, 0])]:
        try:
            old.certify(n, bad)
        except ValueError:
            continue
        raise AssertionError((n, bad))
    print("exclusions degrees 1..7 and six invalid candidates rejected correctly")
    if large:
        for n, target in ((3, 917285729100), (10, 1282124604611)):
            g = old.candidate(n, 512)
            a, b, c = old.certify(n, g)
            assert a * 10**12 // 1 == target
            print("az.additive replay n m floor candidate deficit_bound", n, 512, target, float(b), float(c))


def numerics(n, m):
    """Independent Gauss-Legendre limit and homogeneous moments. Numerical only."""
    a, p = roots_legendre(m)
    u, p = (a + 1) / 2, p / 2
    target = n * (n - 1) * (1 - u) * u ** (n - 2) * p
    g = target / p
    for _ in range(100):
        g /= g.max()
        t = np.exp(np.arange(-42.0, np.log(100 / g.min()), 0.173))
        e = np.exp(-t[:, None] * g)
        moment = e @ p
        selected = n * 0.173 * g * p * (e.T @ (t * moment ** (n - 1)))
        if abs(selected - target).sum() < 2e-14:
            break
        g *= target / selected
    value = 0.173 * (np.exp(-t) - moment**n).sum() - target @ np.log(g)
    print("numeric univariate optimum n nodes CE residual", n, m, value, abs(selected - target).sum())
    return value


def h_moments(n):
    def d(x):
        return n * (n - 1) * ndtr(-x) * ndtr(x) ** (n - 2) * np.exp(-x * x / 2) / np.sqrt(2 * np.pi)

    truth = np.array([quad(lambda x: x * d(sign * x), 0, 11, epsabs=1e-13)[0] for sign in (1, -1)])
    from fresh import SLOPES

    rates = (-1.50749503,) * 2 if n == 3 else (SLOPES[0], -SLOPES[1])
    for m in (128, 256):
        a, p = roots_legendre(m)
        x = (a + 1) * 5.5
        p = p * 5.5 * np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
        z = np.r_[x * rates[0], x * rates[1]]
        t = np.exp(np.arange(-48, 6 - z.min(), 0.152))
        M = t[:, None] * np.exp(z)
        phi = np.exp(-M)
        moment = phi @ np.tile(p, 2)
        mass = n * 0.152 * np.tile(p, 2) * ((M * phi).T @ (moment ** (n - 1)))
        chosen = mass.reshape(2, -1) @ x
        risk = 0.152 * (np.exp(-t) - moment**n).sum() - truth @ rates
        print("numeric H moments", n, m, "true", *truth, "selected-true", *(chosen - truth), "CE", risk)
        assert abs(chosen - truth).max() < 1e-7


def controls():
    for n in (3, 10):
        for a in range(1, n):
            assert exact_asym(n, a) == count_check(n, a, F(n - 2, n - 1))
        p = np.random.default_rng(872999).random((64, n))
        A, D2 = anova(p)
        pairs = 0
        for i, j in combinations(range(n), 2):
            a, b = p[:, i], p[:, j]
            c = np.minimum(a, b) ** (n - 2)
            d = (n - 2) * (1 - np.maximum(a, b)) * np.maximum(a, b) ** (n - 3)
            v = np.repeat(((1 - c - d) / (n - 2))[:, None], n, 1)
            v[:, i], v[:, j] = np.where(a < b, c, d), np.where(a < b, d, c)
            pairs += v - 1 / n
        err = abs(pairs - (n - 1) * A - D2).max()
        print("all asymmetric partitions exact, ANOVA pair enumeration max", n, err)
        assert err < 2e-13
        h_moments(n)
        for m in (256, 1024):
            numerics(n, m)


def challenge_check(n):
    import torch
    from az import model, zoo
    from challenge import focal, preflight, quartet, boundary, factor

    preflight(n)
    # Positive derivative, same bad ranking as argmax U everywhere.
    margin = lambda u: u * (1 + u.sum(1, keepdims=True))
    test = quartet(n, 65536, 872999)
    d, _, _ = boundary(n, test, lambda x: margin(ndtr(x)))
    exact = factor(n) * (n + 3) / (2 * n * (n + 1))
    print("positive scalar gain null derivative exact vs mean SE", n, exact, *stat(d))
    assert abs(d.mean() - exact) < 5 * stat(d)[1]
    x = np.random.default_rng(872998).normal(size=(128, n))
    seed = 872999
    rng = np.random.default_rng(seed)
    slots = rng.integers(n, size=len(x))
    perm = rng.random((len(x), n - 1)).argsort(1)
    a = []
    for row, c, order in zip(x, slots, perm):
        for j in range(n):
            v = np.sort(np.delete(row, j))[order]
            for k in range(n - 1):
                a.append(np.insert(np.roll(v, -k), c, row[j]))
    t = 1024 if n == 3 else 2048
    w = zoo.checkpoint(0, 1024 * t, (4 if n == 3 else 16, n))
    z = model.logits([w], torch.tensor(np.array(a))[None])[0].numpy()
    y = (z - z.mean(1, keepdims=True)).reshape(len(x), n, n - 1, n).mean(2)
    pick = y[np.arange(len(x)), :, slots]
    m = focal(x, np.random.default_rng(seed), [w])[0]
    print("explicit permuted Torch max focal error", n, abs(m - pick).max())
    np.testing.assert_allclose(m, pick, atol=4e-13)


def replay(n, hom, ce, count=131072):
    import torch
    from az import zoo
    from torch.nn.functional import cross_entropy

    size = (4 if n == 3 else 16, n)
    steps = STEPS
    cuts = [(hom, 0), (ce, 0)] + [(float(a), 1) for a in benchmarks(n).values()]
    print("Torch replay raw unskipped PCG64 streams 873100+n,873200+n", n, count)
    print("s t rawCE SE acc SE then repeat")
    worst = 0.0
    disagreements = 0
    data = [torch.tensor(np.random.default_rng(b + n).standard_normal((count, n))) for b in (873100, 873200)]
    panels = [(x, x.topk(2).indices[:, 1]) for x in data]
    with torch.inference_mode():
        for s in range(5):
            rnn, output = zoo.initialize(s, size).double()
            first = ["-"] * len(cuts)
            for t in steps:
                w = zoo.checkpoint(s, t * 1024, size)
                for p, v in zip((*rnn.parameters(), output.weight), w):
                    p.copy_(torch.tensor(v).reshape(p.shape))
                row = []
                for x, y in panels:
                    z = torch.cat([output(rnn(batch[..., None])[1][0]) for batch in x.split(4096)])
                    raw = forward(x.numpy()[:512], w)
                    worst = max(worst, abs(raw - z[:512].numpy()).max())
                    disagreements += (raw.argmax(1) != z[:512].argmax(1).numpy()).sum()
                    l = cross_entropy(z, y, reduction="none").numpy()
                    a = (z.argmax(1) == y).numpy()
                    row.append([stat(l), stat(a)])
                print(s, t, *[f"{q:.7f}" for q in np.ravel(row)])
                for k, (b, j) in enumerate(cuts):
                    if first[k] == "-" and all((1 if j else -1) * (r[j][0] - b) > 4 * r[j][1] for r in row):
                        first[k] = t
            print("first raw unskipped hom CE scalar group powers all_additive", n, s, *first)
    print("forward 512 per state max abs and disagreements", worst, disagreements)
    assert worst < 1e-10


def coupling(n):
    """Sum true runner-up masses by pair and entire prefix through its second item."""
    from collections import defaultdict

    p = F(1, n - 1)
    mass = defaultdict(lambda: [F(), F()])
    for code in range(1 << n):
        b = [(code >> j) & 1 for j in range(n)]
        u = [(n - j) * (1 - p) if not bit else n + 1 - p * (n - j) for j, bit in enumerate(b)]
        target = sorted(range(n), key=u.__getitem__)[-2]
        tail = [j for j in range(2, n) if b[j]]
        k = len(tail)
        i, j = (0, 1) if k < 2 else tail[2 * (k // 2) - 2 : 2 * (k // 2)]
        assert target in (i, j)
        keep = 1 if k % 2 else F(n - 1 - j, n - 2)
        value = tuple(b[: j + 1]), i, j
        mass[value][target == j] += keep * p ** sum(b) * (1 - p) ** (n - sum(b))
    assert all(x == y for x, y in mass.values())
    assert 1 - sum(x + y for x, y in mass.values()) / 4 == parity_cap(n)
    a = F(n - 3, n - 2)
    tail = a**301 / ((n + 301) * (1 - a))
    s = sum(a**j / (n + j) for j in range(301))
    rank = (1 + F(n - 1, n - 2) * (s + tail)) / 2
    print(
        "coupling n prefixes rankflow upper ceil12, parity cap exact decimal",
        n,
        len(mass),
        -(-rank * 10**12 // 1) / 1e12,
        parity_cap(n),
        float(parity_cap(n)),
    )


def envelope_check(n):
    from confidence import draw, envelope, loss
    from scores import metrics, nets

    x, y, _, bad = draw(np.random.default_rng(872999), 4096, n)
    largest = 0
    for w in nets(n, STEPS[:5]).values():
        C, _ = envelope(w)
        z = forward(x, w)
        assert (np.ptp(z, axis=1) <= C * abs(x).max(1) + 1e-10).all()
        L = loss(z, z[np.arange(len(z)), y])
        largest = max(largest, abs(L - metrics(z, y)[0]).max())
    print("envelope and polynomial loss vs float64 library, seed 872999", n, bad.sum(), largest)
    assert largest < 1e-6
