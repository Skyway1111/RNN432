import itertools
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az import field
from az.estimators import hybrid as h, refine
from geometry import Hits, cells, latin, limits, masses, models, nested, small_grid, winners


def dense(f, L):
    a = np.arange(L)
    widths = np.maximum(0., np.minimum(f.right[:, None]*L, a+1)-np.maximum(f.left[:, None]*L, a))
    p = np.zeros((len(f.p), L))
    np.add.at(p, f.cell, widths)
    return p


def explicit(f, w, group):
    I = w*w*f.p*(1-f.p)
    row = I.copy()
    for g in np.unique(group):
        ix = np.flatnonzero(group == g)
        L = len(ix)
        if L == 1:
            continue
        x = dense(f, L)[ix]
        np.testing.assert_allclose(x.mean(1), f.p[ix], atol=5e-14, rtol=0)
        z = (x-x.mean(1)[:, None])*w[ix, None]
        cov = z@z.T/L
        row[ix] -= (cov.sum(1)-cov.diagonal())/(L-1)
    return row


def algebra():
    rng = np.random.default_rng(5480000)
    worst = 0.
    for n in (1, 2, 4, 6, 13, 181):
        for t in range(10):
            w = rng.random(n)
            group = rng.integers(0, (t % 4)+1, n)
            x = np.sort(rng.random((n, 10)), axis=1)
            i = np.repeat(np.arange(n), 5)
            a, b = x[:, ::2].ravel(), x[:, 1::2].ravel()
            f = Hits(i, a, b, np.bincount(i, b-a))
            y = np.sort(rng.random((n, 4)), axis=1)
            j = np.repeat(np.arange(n), 2)
            g = Hits(j, y[:, ::2].ravel(), y[:, 1::2].ravel(), (y[:, 1::2]-y[:, ::2]).sum(1))
            overlap = np.maximum(0., np.minimum(x[:, 1::2, None], y[:, None, 1::2])-
                                 np.maximum(x[:, ::2, None], y[:, None, ::2])).sum((1, 2))
            np.testing.assert_allclose(f.residual(g), f.p+g.p-2*overlap-(f.p-g.p)**2, atol=3e-13, rtol=0)
            v, loss = latin(f, w, group)
            d = explicit(f, w, group)
            worst = max(worst, np.max(abs(v-d)))
            np.testing.assert_allclose(v, d, atol=2e-12, rtol=0)
            least = latin(nested(f), w, group)[0].sum()
            bound = limits(f, w, group)[1].sum()
            assert v.sum() >= least-1e-12 and least >= bound-1e-12
            if n <= 6 and group.max() == 0:
                p = dense(f, n)
                means, variances = [], []
                for perm in itertools.permutations(range(n)):
                    m = p[np.arange(n), perm]
                    means.append(w@m)
                    variances.append((w*w)@(m*(1-m)))
                np.testing.assert_allclose(v.sum(), np.var(means)+np.mean(variances), atol=1e-13)
                np.testing.assert_allclose(loss.sum(), np.mean(variances), atol=1e-13)
    print("dense covariance, paired residual, finite permutation enumeration passed; max", worst)


def forward(w, g, rows, y):
    n = g.x.shape[1]
    a, r, o = field.unpack(w, 4 if len(w) == 4*(5+n) else 16, n)
    x = g.x[rows].copy()
    ix = np.arange(len(rows)), g.idx[rows, 2]
    f = ndtr(x[ix])
    x[ix] = ndtri(f+(h.TOP-f)*y)
    state = np.zeros((len(rows), len(a)))
    for t in x.T:
        state = np.maximum(state@r.T+t[:, None]*a, 0)
    return (state@o.T).argmax(1) == np.argsort(x, axis=1)[:, -2]


def direct(runs, rows, y):
    pos = np.searchsorted(runs[:, 0]+runs[:, 3], rows+y)
    if not len(runs):
        return np.zeros(len(y), bool)
    ix = np.minimum(pos, len(runs)-1)
    return (pos < len(runs)) & (rows == runs[ix, 0]) & (y >= runs[ix, 2])


def integration(small=False):
    seed = 5480002 if small else 5480001
    gen = np.random.default_rng(seed)
    g = small_grid(seed) if small else h.lines(np.full(8, 1), gen)
    count = np.full(len(g.x), 5) if small else h.POINTS[g.idx[:, 2]-2]
    c = cells(g, count)
    spec, trial = h.trials(g.x, g.idx, g.widths, gen, count, .65, "edge")
    np.testing.assert_allclose(trial[:, 2], c.b-c.a, atol=1e-15, rtol=0)
    lo = ndtr(g.x[c.row, g.idx[c.row, 2]])
    y = (ndtr(trial[:, 0])-lo)/(h.TOP-lo)
    np.testing.assert_array_equal(trial[:, 1], g.idx[c.row, (c.band+1) % 3])
    for group in np.unique(c.group):
        take = c.group == group
        jitter = ((y-c.a)/(c.b-c.a))[take]
        np.testing.assert_array_equal(np.sort((jitter*len(jitter)).astype(int)), np.arange(len(jitter)))
    worst = 0.
    for age in (0, 2**24, 2**30):
        for w in models(age, small):
            full, leaders, chord, hinge, zero = winners(w, g)
            m = masses(full, len(g.x))
            if not small:
                exact = refine.sweep(field.unpack(w, 16, 10), g.x, g.idx, h.HIGH)
                worst = max(worst, np.max(np.abs(exact[:, :3]-m)))
                np.testing.assert_allclose(exact[:, :3], m, atol=1e-8, rtol=0)
            np.testing.assert_array_equal(direct(full, c.row, y), forward(w, g, c.row, y))
            np.testing.assert_array_equal(direct(full, c.row, y)[g.idx[c.row, 2] == g.x.shape[1]-1],
                                          direct(hinge, c.row, y)[g.idx[c.row, 2] == g.x.shape[1]-1])
            for rule in (c, cells(g, count, aligned=False)):
                f = rule.intersect(full)
                v, loss = latin(f, rule.weight, rule.group)
                if rule is c:
                    e = explicit(f, rule.weight, rule.group)
                    np.testing.assert_allclose(e, v, atol=2e-17, rtol=0)
                np.testing.assert_allclose(f.residual(f), 0., atol=3e-13, rtol=0)
                # Independent cell-by-cell integration without dropping constant cells.
                p = np.zeros(len(rule.row))
                for line, _, a, b in full:
                    ix = rule.row == line
                    p[ix] += np.maximum(0, np.minimum(rule.b[ix], b)-np.maximum(rule.a[ix], a))
                p /= rule.b-rule.a
                np.testing.assert_allclose(p*(1-p), f.p*(1-f.p), atol=2e-12, rtol=0)
    print("small" if small else "large", "15 models x", len(g.x), "rows, direct decisions", len(y)*15,
          "max sweep discrepancy", worst)


if __name__ == "__main__":
    algebra()
    if "--algebra" not in sys.argv:
        integration()
        integration(True)
