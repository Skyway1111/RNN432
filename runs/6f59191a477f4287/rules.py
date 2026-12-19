"""Balanced histories and point rules with independent full-precision prefix reuse."""
import ctypes
from functools import cache
from itertools import permutations

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

from az import field, panel
from az.estimators import refine
from az.native import F64, I32, INT, kernel
from experiments import conditional_integral as ci, gap_lines
from stats import HERE, rng

SETUP = 24000
LINE = 720
RADIUS = 40
NODE = 36
FAMILY = 420
FAMS = np.array(list(permutations(range(10), 3)))
FREE = np.where(~(np.arange(10)[None, :, None] == FAMS[:, None, :]).any(2))[1].reshape(-1, 7)


@cache
def inputs():
    # Direction 3 is a pre-existing perturbation identifier, not an audit layout seed.
    weights = panel.terminals()
    return np.stack([gap_lines.perturbed(weights, 3, s) for s in range(2)], axis=1)


@cache
def engine():
    return kernel(HERE / "points.cpp", "points",
                  (F64, INT, F64, I32, F64, ctypes.c_longlong, INT, F64),
                  "-march=native", "-mprefer-vector-width=512", "-fno-math-errno")


def points(w, x, spec, trial, limit=2**48, dense=False):
    result = np.zeros((len(x), 2))
    engine()(w, len(x), x, spec, trial, int(limit), int(dense), result)
    return result


def divide(q, count):
    rows = np.arange(len(q))
    c = np.ones(q.shape, dtype=int)
    for i in range(3, int(count.max())):
        best = (q*q/(c*(c+1))).argmax(1)
        c[rows, best] += count > i
    return c


def trials(x, idx, size, gen, counts=8, curve=0., latin=False, top=ci.TOP):
    """Stratify within true-label bands and optionally move cuts toward ties."""
    k = idx[:, 2]
    count = np.broadcast_to(counts, k.shape).astype(int)
    c = divide(size, count)
    nr = len(k)
    row, band = np.divmod(np.repeat(np.arange(nr*3), c.ravel()), 3)
    serial = np.arange(len(row)) - np.repeat(np.cumsum(c.ravel()) - c.ravel(), c.ravel())
    a = serial / c[row, band]
    b = (serial + 1) / c[row, band]
    if curve:
        def warp(u):
            # Third-arrival band borders just one true tie, the middle borders two.
            return u + curve*u*(1-u)*np.where(band == 0, 1, np.where(band == 1, 2*u-1, -1))

        a, b = warp(a), warp(b)
    start = np.c_[np.zeros(nr), size[:, 0], 1-size[:, 2]]
    mass = (b-a)*size[row, band]
    jitter = gen.random(len(row))
    if latin in ("edge", "cell"):
        # Jitter away from the nearest label boundary. Separate cells that touch
        # the same edge from cells in the interior, then balance offsets per class.
        left = (serial == 0) & (band != 0)
        right = (serial+1 == c[row, band]) & (band != 2)
        group = 4*band + 2*left + right
        if latin == "cell":
            # No two points in one history enter the same permutation.
            group = 16*group + serial
        perm = gen.permutation(len(group))
        order = perm[np.argsort(group[perm], kind="stable")]
        group_n = np.bincount(group)
        offset = (np.cumsum(group_n)-group_n)[group]
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        jitter = (rank-offset+jitter)/group_n[group]
    elif latin:
        jitter = (gen.permutation(len(row)) + jitter) / len(row)
    u = start[row, band] + a*size[row, band] + jitter*mass
    f = ndtr(x[np.arange(nr), k])[row]
    value = ndtri(f+(top-f)*u)
    label = idx[row, (band+1) % 3]
    spec = np.column_stack([count, k]).astype(np.int32)
    return spec, np.column_stack([value, label, mass])


def pilot():
    # Cheap oracle comparisons: no scheduled fresh layout or scored model enters.
    x, idx, q = ci.histories(4, "joint", rng(5190005))
    pair = inputs()[0]
    spec, t = trials(x, idx, q, rng(5190006))
    published = ci.eight(pair, x, idx, q, rng(5190006))
    for s, w in enumerate(pair):
        active = points(w, x, spec, t)
        dense = points(w, x, spec, t, dense=True)
        np.testing.assert_allclose(active[:, 0], published[s], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(active[:, 0], dense[:, 0])
        k = idx[:, 2].astype(int)
        expected = 17 + 288*(k-1) + 8*(204 + 288*(9-k))
        np.testing.assert_array_equal(dense[:, 1], expected)
        for full, strict in [(active, False), (dense, True)]:
            for diff in (-1, 0, 1):
                end = 624 - (diff < 0)
                y = points(w, x, spec, t, int(full[:624, 1].sum())+diff, dense=strict)
                np.testing.assert_array_equal(y[:end], full[:end])
                assert not y[end:].any()
    # Independent active cost recount without prefix reuse.
    k = idx[:, 2].astype(int)
    ns = 512
    xx = np.repeat(x[:ns], 8, axis=0)
    xx[np.arange(len(xx)), np.repeat(k[:ns], 8)] = t[:len(xx), 0]
    a, R, O = field.unpack(pair[1], 16, 10)
    h = np.maximum(xx[:, :1]*a, 0)
    cost = np.full(ns, 17 + 8*12)
    for step in range(1, 10):
        h = np.maximum(h@R.T + xx[:, step:step+1]*a, 0)
        act = np.count_nonzero(h, axis=1).reshape(ns, 8)
        cost += np.where(step < k[:ns], 32+16*act[:, 0], (32+(16 if step<9 else 10)*act).sum(1))
    np.testing.assert_array_equal(cost, active[:ns, 1])
    print("Independent prefix price, outputs, 12 exact cap boundaries, dense count verified")
    vals = []
    for i in range(32):
        x, idx, q = ci.histories(8, "joint", rng(5190007, i))
        f = x[np.arange(len(x)), idx[:, 2]]
        z = x/np.sqrt(np.sum(x*x, 1)-f*f)[:, None]
        spec, t = trials(x, idx, q, rng(5190008, i))
        costs = []
        for w in inputs()[i]:
            p = points(w, x, spec, t)
            a = refine.sweep(field.unpack(w, 16, 10), z, idx, 5., angular=True)
            g = refine.sweep(field.unpack(w, 16, 10), x, idx, 5.5)
            prob = g[:, :3].sum(1)
            row = np.c_[g[:, 3]+LINE, a[:, 3]+LINE+RADIUS, p[:, 1]+LINE+NODE*8,
                        (p[:, 0]-prob)**2, prob]
            data = row[np.argsort(idx[:, 2])].reshape(-1, 8, row.shape[1])
            costs.append([np.r_[row[idx[:, 2]==j].mean(0),
                                np.mean([row[(idx==v).all(1), -1].var(ddof=1)
                                         for v in ci.ROLES if v[2]==j])]
                          for j in range(2, 10)])
        vals.extend(costs)
    values = np.array(vals)
    print("k 2..9 mean G A E8 work per row, E8 squared residual, mean G, within-role G variance")
    print(values.mean(0).round(5))
    nk = np.arange(2, 10)*np.arange(1, 9)
    print("10/50/90/100% cap spent by G A E8 on original number of rows")
    print(np.quantile((values[..., :3] * nk[None, :, None]).sum(1)/2160000, [.1,.5,.9,1.], axis=0))


if __name__ == "__main__":
    pilot()
