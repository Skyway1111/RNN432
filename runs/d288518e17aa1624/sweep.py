"""Conditional lower bounds with independently enumerated analytic cross-checks."""
import ctypes
import itertools
import subprocess
import tempfile

import numpy as np
from scipy.special import ndtr

from decoder import GROUPS, ROOT, pulse, rank_pair, rng, state
from report import simultaneous, table

SEEDS = (5516000, 5518500)
BANDS = ("H", "M", "L", "nonrecord", "pulse high", "pulse low", "all")
KEYS = ("mass", "constant", "last oracle", "two free", "two + oracle", "extra", "redraw", "slopeLB", "slopeUB")
ORDER = ("correct", "BayesError", "redrawFlip")


def kernel():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = tmp + "/sweep.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(ROOT / "sweep.cpp"),
                        "-o", path], check=True)
        fun = ctypes.CDLL(path).integrate
        fun.argtypes = [ctypes.c_int] * 3 + [np.ctypeslib.ndpointer(float, flags="C_CONTIGUOUS")] * 8
        fun.restype = None
        return fun


def bounds(edges):
    # Minimize mass of forced errors over all class slope orders by choosing the last class.
    n = edges.shape[1]
    ids = np.arange(2 ** n)
    bits = 1 << np.arange(n)
    member = (ids[:, None] & bits) > 0
    cost = edges @ member.T
    best = np.zeros((len(edges), len(ids)))
    for k in range(1, n + 1):
        states = ids[member.sum(1) == k]
        prev = states[:, None] ^ bits
        choices = best[:, prev] + cost[:, :, states].transpose(0, 2, 1)
        best[:, states] = np.where(member[states], choices, np.inf).min(2)
    if n == 3:
        brute = np.min([np.tril(edges[:, p][:, :, p], -1).sum((1, 2))
                        for p in itertools.permutations(range(n))], axis=0)
        np.testing.assert_allclose(best[:, -1], brute, atol=1.e-10)
    return best[:, -1]


def independent(w, r, t, cond, reference, signs):
    # Find every score-line crossing on each joint hinge cell; midpoint evaluation resolves priority.
    a, _, o = w
    m, s, threshold, i, j = cond
    knots = np.sort(np.clip(np.r_[-12, 12, -r / a, -t / a, m, s, threshold], -12, 12))
    x = np.unique(knots)
    def calc(y):
        z = (r + y[:, None] * a).clip(min=0) @ o.T
        other = (t + y[:, None] * a).clip(min=0) @ o.T
        g = (z - other) @ (np.eye(len(o))[int(i)] - np.eye(len(o))[int(j)])
        return z, g
    z, g = calc(x)
    u, v = np.triu_indices(len(o), 1)
    gaps = np.column_stack([g, z[:, u] - z[:, v]])
    k, l = np.nonzero(gaps[:-1] * gaps[1:] < 0)
    y = x[k] + (x[k + 1] - x[k]) * gaps[k, l] / (gaps[k, l] - gaps[k + 1, l])
    allx = np.unique(np.r_[x, y])
    center = (allx[:-1] + allx[1:]) / 2
    z, g = calc(center)
    weights = np.diff(ndtr(allx))
    win = z.argmax(1)
    for b, take in enumerate((center > m, (center < m) & (center > s), center < s, center < m,
                              center > threshold, center < threshold, center < 12)):
        p = np.bincount(win, weights=weights * take, minlength=len(o))
        a1, a2 = np.sort(p)[-2:]
        b1, b2 = np.sort(p[:-1])[-2:]
        np.testing.assert_allclose([p.sum(), p.sum() - a2, p[:-1].sum() - b2, p.sum() - a2 - a1,
                                    p[:-1].sum() - b2 - b1], reference[b, :5], atol=2.e-9, err_msg=str((b,cond,p,reference)))
    ref = [weights[(center > m) & (g > 0)].sum(), weights[(center < s) & (g < 0)].sum()]
    np.testing.assert_allclose(signs, ref, atol=1.e-8)


def evaluate(fn, w, seed, n):
    a, r, o = [np.ascontiguousarray(x, dtype=float) for x in w]
    assert np.all(a != 0)
    j = pulse(w)
    x = rng(seed, 0).normal(size=(n, len(o) - 1))
    t, top, second, m, s = rank_pair(x)
    dp = state(w, x) @ r.T
    dt = state(w, t) @ r.T
    conditions = np.column_stack((m, s, -dp[:, j] / a[j], top, second))
    assert np.max(abs(conditions[:, :2])) < 12
    stats = np.zeros((n, 7, 7))
    edges = np.zeros((7, len(o), len(o)))
    signs = np.zeros((n, 2))
    fn(n, len(o), len(a), a, dp, dt, o, conditions, stats, edges, signs)
    for k in range(2):
        independent(w, dp[k], dt[k], conditions[k], stats[k], signs[k])
    total = np.column_stack((ndtr(-m), ndtr(m) - ndtr(s), ndtr(s), ndtr(m), ndtr(-conditions[:, 2]),
                             ndtr(conditions[:, 2]), np.ones(n)))
    np.testing.assert_allclose(stats[:, :, 0], total, atol=5.e-12, rtol=1.e-10)
    assert stats.min() > -1.e-11 and np.min(total[:, [0, 2]] - signs) >= -1.e-10
    slope = bounds(edges) / n
    result = stats.mean(0)
    assert (slope <= result[:, 1] + 1.e-10).all()
    p = (signs / total[:, [0, 2]]).clip(0, 1)
    weights = np.minimum(ndtr(-m), ndtr(s))
    order = np.stack((p, np.minimum(p, 1 - p), 2 * p * (1 - p)), -1)
    return np.c_[result, slope, slope + result[:, 5]], np.einsum("i,ijk->jk", weights / weights.sum(), order)


def report(full, order):
    vals = []
    for panel in range(2):
        for tag, group in zip(("A", "B", "4x3"), (*GROUPS, slice(304, 309))):
            z = full[panel, group].mean(0)
            w = order[panel, group].mean(0)
            print("panel", panel, tag, "unconditional mass per band", *KEYS)
            table(BANDS, z)
            print("Order H then L min-tail weighting", *ORDER)
            table(["H", "L"], w)
            print("Decision floor for true rank 3, H vs not, pulse. Constant, last oracle, slope LB, slope UB")
            rows = []
            for indices in ([0, 1, 2], [0, 3], [4, 5]):
                rows.append(z[indices].sum(0)[[1, 2, 7, 8]])
            table(["rank3", "record", "pulse"], rows)
            if panel == 0 and tag != "4x3":
                f = full[panel, group]
                c = np.column_stack([order[panel, group, :, 1], f[:, :3, 1].sum(1), f[:, 4:6, 1].sum(1),
                                     f[:, 4:6, 2].sum(1), f[:, :3, 7].sum(1), f[:, 4:6, 7].sum(1),
                                     f[:, 6, 4]])
                vals.append((c, np.ones_like(c)))
    ci, q = simultaneous(vals, 5513003)
    print("Exploratory simultaneous intervals across cohorts and endpoints, PCG64 5513003, z", round(q, 6))
    names = ("H G floor", "L G floor", "rank3 constant", "pulse constant", "pulse+veto",
             "rank3 slope LB", "pulse slope LB", "any two+veto")
    table([f"{k} {name}" for k in "AB" for name in names], ci)
    print("4x3 s0..4 columns H/L G floor, pulse constant, pulse+oracle, pulse slope LB")
    z = full[0, 304:, 4:6].sum(1)
    table([f"s{i}" for i in range(5)], np.column_stack([order[0, 304:, :, 1], z[:, [1, 2, 7]]]))
