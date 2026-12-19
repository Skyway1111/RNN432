"""Independent simultaneous archive validation under the iid uniform-bit sampling model."""

from fractions import Fraction as F
from math import ceil
from functools import cache

import numpy as np
from scipy.special import ndtri

from homogeneous import D, U, normal
from scores import STEPS, benchmarks, forward, nets

Q = 1 << 18


def envelope(w):
    """Exact zonotope over [-1,1]^n. Also absolute path bound for input and roundoff."""
    G, S = 1 << 80, 1 << 32

    def as_int(v):
        q = np.ldexp(v, 80)
        assert (q == np.floor(q)).all()
        return np.frompyfunc(int, 1, 1)(q)

    a, R, V = map(as_int, w)
    n = len(V)
    den = 1
    H = np.zeros((len(a), n), object)
    paths = np.zeros(len(a), object)
    for i in range(n):
        z = R @ H
        z[:, i] += a * den
        paths = (abs(R) @ paths + abs(a) * den) * S
        den *= G * S
        amp = abs(z[:, :n]).sum(1)
        high = amp + np.maximum(z[:, n:], 0).sum(1)
        low = amp + np.maximum(-z[:, n:], 0).sum(1)
        k = S * high // np.maximum(high + low, 1)
        H = np.c_[z * k[:, None], np.diag(np.maximum(low * k, high * (S - k)))]
    y = V @ H
    m = y[:, None] - y[None, :]
    ub = abs(m[:, :, :n]).sum(2) + np.maximum(m[:, :, n:], 0).sum(2)
    return ceil(F(ub.max(), den * G)), ceil(F(max(G * paths.max(), (abs(V) @ paths).max()), den * G))


@cache
def tables():
    table = [normal(i) for i in range(6 * D + 1)]
    assert max(h - l for row in table for l, h in row) * 2**58 < U
    return (np.array([(U - h) / U for (_, h), _ in table]), np.array([l / U for _, (l, _) in table]))


def draw(rng, count, n):
    bits = rng.bit_generator.random_raw((count, n)) >> 11
    u = np.ldexp(bits.astype(float), -53)
    x = ndtri(u)
    bad = (abs(x) >= 6).any(1) | (np.diff(np.sort(bits, axis=1), axis=1) == 0).any(1)
    u[bad], x[bad] = 0.5, 0.0
    # Verify the proposed inverse by Taylor expansion in the containing CDF cell.
    tail, density = tables()
    j = (abs(x) * D).astype(int)
    t = j / D
    h = abs(x) - t
    area = h * (1 + h * (-t / 2 + h * ((t * t - 1) / 6 + h * t * (3 - t * t) / 24)))
    true_tail = np.where(x > 0, 1 - u, u)
    assert abs(tail[j] - density[j] * area - true_tail).max() < 2**-50
    group = np.ceil(abs(x).max(1) * 2).astype(int)
    return x, np.argpartition(bits, -2, axis=1)[:, -2], group, bad


def padding(n, paths):
    pad = []
    for j in range(13):
        dx = F(U, normal(j * (D // 2) + 5)[1][0] * (1 << 48))
        assert dx < F(5, D)
        dz = paths * (dx + F(16 * (n + 1), 1 << 45))
        pad.append(ceil(Q * (2 * dz + F(1, 10**6))) + 1)
    return np.array(pad)


def loss(z, truth):
    # Polynomial log-sum-exp, error below 1e-6 under these checks.
    assert abs(z).max() < 65536
    peak = z.max(1)
    u = np.minimum(peak[:, None] - z, 32) / 64
    a = 1.0
    for j in range(10, 0, -1):
        a = 1 - a * u / j
    for _ in range(6):
        a *= a
    f, b = np.frexp(a.sum(1))
    t = (2 * f - 1) / (2 * f + 1)
    y = 1 / 15
    for j in range(13, 0, -2):
        y = 1 / j + t * t * y
    return peak - truth + (b - 1) * 0.69314718056 + 2 * t * y


def measure(w, pad, B, batch, raw):
    x, y, group, bad = batch
    z = forward(x, w)
    idx = np.arange(len(x)), y
    truth = z[idx]
    vals = (loss(z, truth) * Q).astype(np.int64) if raw else None
    e = pad[group]
    tied = ~bad & (y == 0) & (truth == 0)
    ties = 0
    if tied.any():
        # A strictly silent last layer certifies the fixed-priority winner.
        a, R, _ = w
        h = np.zeros((tied.sum(), len(a)))
        for token in x[tied].T:
            pre = h @ R.T + token[:, None] * a
            h = np.maximum(pre, 0)
        ties = (pre.max(1) * Q < -e[tied]).sum()
    z[idx] = -np.inf
    wins = (~bad & ((truth - z.max(1)) * Q > e)).sum()
    moments = []
    if raw:
        for v in (np.where(bad, 0, np.maximum(0, vals - e)), np.where(bad, B * Q, np.minimum(B * Q, vals + e))):
            total = int(v.sum())
            ss = int(v @ v) if int(v.max()) * total < 2**63 else int(v.astype(object) @ v)
            moments.extend((total, ss))
    return [int(wins), int(ties), *moments]


def product_bound(N, n, B, moments, lo, hi):
    """Lower bounds on log e-values for CE below lo or above hi."""
    a, b, c, d = moments
    tau = F(2 * n * (B - 3), 3 * 36 * 10**8)

    def test(s, ss, mu, bet):
        x = F(s, Q)
        return bet * (x - N * mu) - 2 * bet**2 * (F(ss, Q**2) - 2 * x * mu + N * mu**2)

    return (test(c, d, lo - tau, -min(F(1, 100), F(3, 4 * B))), test(a, b, hi, F(1, 200)))


def run(n, intervals, count=1 << 21, seed=None):
    seed = seed or 913600 + n
    rng = np.random.default_rng(seed)
    ws = nets(n, STEPS[: 6 if n == 3 else 8])
    settings, obs = {}, {}
    for key, w in ws.items():
        C, paths = envelope(w)
        B = 6 * C + 3
        raw = key[1] <= 8192
        settings[key] = w, padding(n, paths), B, raw
        obs[key] = [0] * (6 if raw else 2)
    bad = 0
    for k in range(0, count, 16384):
        batch = draw(rng, min(16384, count - k), n)
        bad += batch[-1].sum()
        for key, (w, pad, B, raw) in settings.items():
            row = measure(w, pad, B, batch, raw)
            obs[key] = [a + b for a, b in zip(obs[key], row)]
    print("simultaneous n N seed bad", n, count, seed, bad)
    print(
        "s t B maxpad strict certified_ties certified_fraction logE floors below/above homogeneous then unrestricted"
    )
    seen = {j: ["-"] * 6 for j in range(5)}
    for (s, t), (strict, ties, *moments) in obs.items():
        hits = strict + ties
        _, pad, B, raw = settings[s, t]
        tests = [product_bound(count, n, B, moments, l, h) for l, h in intervals] if raw else []
        ce = [ok > 11 for ok, no in tests] if raw else [False] * 2
        acc = [hits > count * a and 2 * (hits - count * a) ** 2 > 11 * count for a in benchmarks(n).values()]
        for j, b in enumerate(ce + acc):
            if b and seen[s][j] == "-":
                seen[s][j] = t
        print(
            s, t, B, pad.max() / Q, strict, ties, round(hits / count, 7), *[a // 1 for pair in tests for a in pair]
        )
    for s, first in seen.items():
        print("simultaneous first hom CE scalar group powers all_additive", n, s, *first)
