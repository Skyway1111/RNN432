"""Positionwise integration of both earlier leaders and the fourth threshold.
Finding: research/findings/variance.md
"""

import sys
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtri, roots_jacobi

from az import field, panel
from az.estimators import refine
from experiments import conditional_integral as ci
from experiments import gap_lines

FILE = Path(__file__).resolve().parents[1] / "results/experiments/upper_ranks.npz"


@cache
def gauss(n, a, b):
    s, w = roots_jacobi(n, b - 1, a - 1)
    return (s + 1) / 2, w / w.sum()


@cache
def law(n, spec, idx):
    # idx 0 fourth, 1 smaller-earlier, 2 larger-earlier. CDF under own true law.
    if spec == "raw":
        return np.arange(n), np.full(n, 1 / n)
    if spec == "direct":
        a, b = ((7, 4), (1, 2), (1, 1))[idx]
        q, w = gauss(n, a, b)
        if idx == 0:
            return q, w
        return 1 - (1 - q) ** b, w
    if spec == "exact2":
        assert idx == 1
        y, w = gauss(n, 2, 1)
        return 1 - (1 - y * y) ** 2, 2 * (1 - y * y) * w
    if spec == "p2":
        m = 2
        z, w = gauss(n, m, 1)
        return z**m, w
    raise ValueError(spec)


def rule(ns, forms, swap=False, rep=0):
    # Each rank placement sees a complete product. Reuse identical conditional lower coordinates.
    n = np.prod(ns)
    cells = np.indices(ns).reshape(3, -1)
    idx = np.repeat(ci.ROLES, n, axis=0)
    rng = np.random.default_rng([5213000, int(n), rep])
    u = rng.random((len(idx), 10))
    w = np.ones(len(u)) / len(ci.ROLES)
    q = []
    for j, (k, form) in enumerate(zip(ns, forms)):
        x, y = law(k, form, j)
        loc = np.tile(cells[j], len(ci.ROLES))
        r = x[loc]
        if form == "raw":
            r = (r + u[:, j]) / k
        if j == 0 and form != "direct":
            r = refine.fourth(r)
        q.append(r)
        w *= y[loc]
    f, v, g = q
    s = 1 - np.sqrt(1 - v)
    d = (1 - s) * g
    if swap:
        d, s = s, d
    z = refine.fill_ranks(idx, u, f, d, s)
    x = ndtri(z)
    assert np.min(d) > 0 and np.min(s) > 0 and np.max(d + s) < 1
    np.testing.assert_allclose(w.sum(), 1)
    # true integrated probabilities and inverse effective count
    widths = np.c_[s, d, 1 - s - d]
    return x, idx, w, widths


def eval_rule(w, params):
    x, idx, m, q = rule(*params)
    a = np.empty((len(w), 6))
    for i, theta in enumerate(w):
        z = refine.sweep(field.unpack(theta, 16, 10), x, idx, 8.0)
        assert np.all(z[:, 3] > 0)
        a[i, :3] = m @ (q - z[:, :3])
        a[i, 3:] = 1 - a[i, :3].sum(), 24000 + 1024 * len(z) + z[:, 3].sum(), 1 / (m @ m)
    return a


NS = (3, 4, 5)
TYPES = list(product(("raw", "direct"), repeat=3)) + [
    ("direct", "p2", "direct"),
    ("direct", "direct", "p2"),
    ("direct", "exact2", "direct"),
]


def one(pair, b, rep):
    z = np.empty((2, len(TYPES), 2, 6))
    for k, mode in enumerate(TYPES):
        for swap in (0, 1):
            pars = NS, mode, swap, 1000 + 2 * b + rep
            z[swap, k] = eval_rule(pair, pars)
    return z


def weights():
    return np.stack([gap_lines.perturbed(panel.terminals(), 0, s) for s in range(2)], 1)


def values(raw):
    with np.load(gap_lines.FILE) as z:
        p = z["hits"][0, :, 12:].sum(-1).T / gap_lines.N
    error = raw[..., 3] - p[:, None, None, None, :]
    v = (p * (1 - p) * gap_lines.N / (gap_lines.N - 1))[:, None, None, None, :]
    mse = error**2 - v / gap_lines.N
    iid = v / (raw[..., 4] // 2880)
    # start x parameterization x rule x scale x statistic
    return np.stack((1000 * error, mse, iid), -1).mean(1)


def claims(s):
    bias = s[..., 0]
    b, d = bias[..., 0, :, :], bias[..., 1, :, :]
    cost = s[..., 0, 9, :, 1] / s[..., 0, 9, :, 2]
    return np.concatenate(
        [
            d[..., 7, :],
            d[..., 7, :] - b[..., 7, :],
            d[..., 7, :] + b[..., 7, :],
            0.4 * d[..., 7, :] - d[..., 5, :],
            0.4 * d[..., 7, :] + d[..., 5, :],
            d[..., 7, :] - d[..., 8, :],
            d[..., 7, :] + d[..., 8, :],
            cost,
            b[..., 4, :],
            b[..., 1, :],
        ],
        -1,
    )


def score(raw):
    v = values(raw)
    k = np.random.default_rng(5213001).multinomial(len(v), np.full(len(v), 1 / len(v)), size=20000)
    avg = v.mean(0)
    print("means x 1000, ratio per spend")
    r = avg[..., 1] / avg[..., 2]
    for i, s in enumerate(["B normalized by earlier tail", "D normalized by fourth tail"]):
        print(s)
        for j, m in enumerate(TYPES):
            print(j, " ".join(m), avg[i, j, :, 0].round(5), r[i, j].round(5))
    obs = claims(avg)
    samples = claims((k @ v.reshape(len(v), -1) / len(v)).reshape(-1, *avg.shape))
    sd = samples.std(0, ddof=1)
    q = np.quantile(np.max(np.abs((samples - obs) / sd), 1), 0.95)
    print("simultaneous 95% bands", q)
    names = [
        a + " " + str(t)
        for a in (
            "D",
            "D-B",
            "D+B",
            ".4D−D(rS)",
            ".4D+D(rS)",
            "D−D(power)",
            "D+D(power)",
            "B(powerG) risk",
            "B(F)",
            "B(G)",
        )
        for t in gap_lines.SCALES
    ]
    for a, y, t in zip(names, obs, q * sd):
        print("%20s %9.5f [%9.5f,%9.5f]" % (a, y, y - t, y + t))
    # net signed errors from calibrated bands and per-role variations
    for i in range(2):
        m = np.full(3, 1 / 3)
        p = np.full(3, 0.33459472946721)
        p[i] = 0.330810541065574
        adjust = 1000 * (raw[:, :, i, 8, :, :3].mean((0, 1)) @ (1 - m / p))
        print("axis", i, "power after recal", avg[i, 8, :, 0] + adjust)
        for j in [1, 2, 4, 5, 7, 8, 9, 10]:
            print(
                "vs random",
                j,
                "probability difference by band x1000",
                1000 * (raw[:, :, i, 0, :, :3] - raw[:, :, i, j, :, :3]).mean((0, 1)),
            )


def verify(w):
    for mode in TYPES[7:]:
        for swap in (0, 1):
            _, _, m, q = rule(NS, mode, swap, 9000)
            target = np.full(3, 1 / 3)
            if mode[1] == "p2":
                target[:] = 0.33459472946721
                target[swap] = 0.330810541065574
            np.testing.assert_allclose(m @ q, target, rtol=0, atol=1e-10)
    with np.load(FILE) as z:
        rows = z["a"]
    indices = range(len(rows)) if "--verify-all" in sys.argv else (0,)
    for i in indices:
        for rep in (0, 1):
            np.testing.assert_allclose(
                one(w[i + 12], i + 12, rep), rows[i, rep], rtol=1e-11, atol=1e-11
            )
    print("verified", len(indices), "starts × 2 layouts × 22 rules × 2 scales")


if __name__ == "__main__":
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(weights())
    else:
        if "--generate" in sys.argv:
            data = np.array(
                [[one(pair, b, r) for r in (0, 1)] for b, pair in enumerate(weights()) if b >= 12]
            )
            np.savez_compressed(FILE, a=data)
        with np.load(FILE) as z:
            score(z["a"])
