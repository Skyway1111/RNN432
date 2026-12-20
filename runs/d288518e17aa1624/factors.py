"""Exchange independent coordinates of min-mass quartets in every order."""
from math import comb

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit, ndtr, ndtri

from decoder import GROUPS, quartets, rng, slopes
from report import simultaneous, table

FACTORS = ("positions", "lower", "second", "gap", "tails")
STAT = ("correct", "flip", "lost", "fixed", "sameFail")
RULES = ("native", "donor", "xRedraw", "mean", "threshold", "meanP", "pulsesP",
         "nnls", "logistic", "one", "two", "four", "eight", "var4", "size4", "commonP", "shiftedP")
SEEDS = (5514000, 5515000)


def area(t, s):
    # Conditional on the second's CDF s, the max's survival t has density proportional to min(s,t).
    return np.where(t <= s, t ** 2 / 2, s * t - s ** 2 / 2)


class Factors:
    def __init__(self, data):
        p, _, a, b, x, _ = data
        i = np.arange(len(p))
        self.a, self.b = np.minimum(a, b), np.maximum(a, b)
        t, s = ndtr(-p[i, a]), ndtr(p[i, b])
        self.s = s
        self.gap = area(t, s) / area(1 - s, s)
        self.lower = ndtr(p) / s[:, None]
        self.lower[i, a] = self.lower[i, b] = 0
        self.h, self.l = ndtr(-x[:, 0]) / t, ndtr(x[:, 1]) / s
        self.take = self.lower > 0


def layout(src, dest, common):
    if src is dest:
        return src.lower
    out = np.zeros_like(src.lower)
    if common:
        shared = src.take & dest.take
        out[shared] = src.lower[shared]
        out[dest.take & ~shared] = src.lower[src.take & ~shared]
    else:
        out[dest.take] = src.lower[src.take]
    return out


def combine(pos, low, sec, gap, x, y, common=True):
    s = sec.s
    b = gap.gap * area(1 - s, s)
    t = np.where(b <= s ** 2 / 2, np.sqrt(2 * b), b / s + s / 2)
    p = ndtri(layout(low, pos, common) * s[:, None])
    i, a, b = np.arange(len(p)), pos.a, pos.b
    m, v = -ndtri(t), ndtri(s)
    p[i, a], p[i, b] = m, v
    other = p.copy()
    other[i, a], other[i, b] = v, m
    ends = [np.c_[-ndtri(e.h * t), ndtri(e.l * s)] for e in (x, y)]
    return (p, other, a, b, *ends)


def signed(summary, c, gate, actual):
    z = (c[:, None] * gate).sum(-1)
    hit = z * [1, -1] > 0
    out = np.stack((hit, hit != actual, actual & ~hit, hit & ~actual, ~hit & ~actual), axis=2)
    summary.append(out.sum(0))


def pair_index(a, b):
    return 9 * np.minimum(a, b) + np.maximum(a, b)


def fixed(c, gate):
    exact = np.einsum("ij,ikj->ik", c, gate)
    constrained, learnt = [], []
    scale = np.linalg.norm(c, axis=1, keepdims=True).clip(min=1.e-15)
    for k in range(2):
        # The nonnegative coefficients can be normalized by their maximum with no change of sign.
        x = c / scale
        init = nnls(x, exact[:, k] / scale[:, 0])[0]
        constrained.append(init)
        a = x * np.sign(exact[:, k, None])
        def loss(q):
            margin = a @ q
            v = np.logaddexp(0, -margin).mean() + 5.e-6 * (q @ q)
            return v, -(expit(-margin) @ a) / len(a) + 1.e-5 * q
        opt = minimize(loss, init, jac=True, bounds=[(0, None)] * len(init), method="L-BFGS-B",
                       options={"ftol": 1.e-10, "gtol": 1.e-7})
        assert opt.success, opt.message
        learnt.append(opt.x)
    q = np.array([constrained, learnt])
    return q / q.max(2, keepdims=True).clip(min=1)


def experiment(w, seed, n):
    train = quartets(rng(seed, 0), 4096, 10)
    a = quartets(rng(seed, 1), n, 10)
    b = quartets(rng(seed, 2), n, 10)
    fa, fb = Factors(a), Factors(b)
    c, q, *_ = slopes(w, a)
    bd, qd, *_ = slopes(w, b)
    ct, qt, *_ = slopes(w, train)
    actual = (np.einsum("ij,ikj->ik", c, q) * [1, -1] > 0)
    transfer = np.empty((32, 2, len(STAT)), int)
    for m in range(16):
        data = combine(*[fb if m & (1 << j) else fa for j in range(4)], fa, fb)
        cx, g, h, _ = slopes(w, data)
        if m in (0, 15):
            np.testing.assert_allclose(cx, (c if m == 0 else bd), atol=1.e-8, rtol=1.e-9)
            v = (g - q if m == 0 else h - qd)
            assert abs(v * cx[:, None]).max() < 2.e-8
        row = []
        for gate in (g, h):
            signed(row, c, gate, actual)
        transfer[[m, m + 16]] = row
    mean = qt.mean(0)
    loc = pair_index(train[2], train[3])
    ids = pair_index(a[2], a[3])
    ia, ib = np.triu_indices(9, 1)
    cond = np.zeros((81, 2, 16))
    keys = pair_index(ia, ib)
    cond[keys] = np.array([qt[loc == k].mean(0) for k in keys])
    p, t = np.eye(9)[ia], np.eye(9)[ib]
    ends = np.tile([1.5, 0.], (len(p), 1))
    pulses = np.zeros_like(cond)
    pulses[keys] = slopes(w, (p + t * .5, t + p * .5, ia, ib, ends, ends))[1]
    # Restore exact q at just k selected units, ranked independently for each tail.
    power = ((ct[:, None] * (qt - mean)) ** 2).mean(0)
    def restore(k, score):
        keep = np.argsort(np.argsort(-score, axis=1), axis=1) < k
        return np.where(keep, q, mean)
    scores = [q, qd, slopes(w, combine(fa, fa, fa, fa, fa, fb))[2], mean, (mean > .5),
              cond[ids], pulses[ids], *fixed(ct, qt)]
    scores += [restore(k, power) for k in (1, 2, 4, 8)]
    scores += [restore(4, qt.var(0)), restore(4, (ct ** 2).mean(0, keepdims=True))]
    scores += [slopes(w, combine(fb, fa, fa, fa, fa, fb, swap))[1] for swap in (True, False)]
    rows = []
    for gate in scores:
        signed(rows, c, gate, actual)
    assert len(rows) == len(RULES)
    np.testing.assert_array_equal(transfer[[0, 31, 16, 1]], np.array(rows)[[0, 1, 2, -2]])
    return transfer, np.array(rows)


def allocations(raw):
    # For a loss, prefix-minus-after. Gross flips in the opposite order.
    w = np.zeros((5, 32))
    for k in range(5):
        for m in range(32):
            if not m & (1 << k):
                v = 1 / (5 * comb(4, int(m).bit_count()))
                w[k, m] += v
                w[k, m | (1 << k)] -= v
    delta = np.einsum("ij,...jkl->...ikl", w, raw)
    np.testing.assert_allclose(delta.sum(-3), raw[..., 0, :, :] - raw[..., -1, :, :], atol=1.e-10)
    return delta


def report(arrays, n):
    transfer, scores = arrays
    raw = transfer / n
    impact = allocations(raw)
    for panel in range(2):
        for tag, group in zip("AB", GROUPS):
            v = scores[panel, group].mean(0) / n
            print("Panel", panel, tag, "H then L", *STAT, "(sameFail is unconditional)")
            table(RULES, v.reshape(len(RULES), -1))
            print("Only this factor swapped: H loss/flip, L loss/flip")
            g = raw[panel, group].mean(0)
            one = g[2 ** np.arange(5), :, :2] - g[0, :, :2]
            table(FACTORS, (one * [-1, 1]).reshape(5, -1))
            print("Average incremental contribution over all 120 switch orders: H loss/flip, L loss/flip")
            out = impact[panel, group].mean(0)[:, :, :2] * [1, -1]
            table(FACTORS, out.reshape(5, -1))
            print("Of the native sign failures retained (H L) by rule:")
            table(RULES, v[:, :, 4] / v[0, :, 4])
    values = []
    names = ("H position loss", "L position loss", "L position minus other 4",
             "L second+gap loss", "L logistic gain over mean", "L four over mean", "H four over mean")
    for group in GROUPS:
        c = impact[0, group, :, :, 0]
        s = scores[0, group, :, :, 0] / n
        t = np.column_stack([c[:, 0, 0], c[:, 0, 1], c[:, 0, 1] - c[:, 1:, 1].sum(1),
                             c[:, 2:4, 1].sum(1), s[:, 8, 1] - s[:, 3, 1], s[:, 11, 1] - s[:, 3, 1],
                             s[:, 11, 0] - s[:, 3, 0]])
        values.append((t, np.ones_like(t)))
    ci, z = simultaneous(values, 5513001)
    print("Exploratory simultaneous bounds across 14 estimates, 20k, PCG64 5513001, multiplier", round(z, 6))
    table([f"{g} {x}" for g in "AB" for x in names], ci)
