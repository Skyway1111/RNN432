"""Two tie probes and counterfactual groupings. The true jitter is never used to choose a probe."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az import field
from az.estimators import hybrid as h
from geometry import cells, latin, models, small_grid, sums, winners
from study import FINAL, HERE, large

KEYS = ("I", "V", "width", "tie", "tangent", "arrival", "active", "direction",
        "Rtangent", "Rarrival", "Itangent", "Iarrival", "Rleader")


def anchors(w, g, audit):
    """At B and A: the old leader minus X, its derivative, and its gradient w.r.t. arrival state."""
    size, n = g.x.shape
    a, r, o = field.unpack(w, 16 if n == 10 else 4, n)
    rows = np.arange(size)
    i, j, k = g.idx.T
    old = np.column_stack((j, i))
    knots = g.x[rows[:, None], old]
    h0 = np.zeros((size, 2, len(a)))
    deriv = np.zeros_like(h0)
    activation = []
    drive = np.zeros((size, len(a)))
    for t in range(n):
        x = np.where((k == t)[:, None], knots, g.x[:, t, None])
        prev = h0@r.T
        drive[k == t] = prev[k == t, 0]
        h0 = np.maximum(prev+x[..., None]*a, 0.)
        deriv = (deriv@r.T+(k == t)[:, None, None]*a)*(h0 > 0)
        activation.append(h0 > 0)
    z = h0@o.T
    contrast = o[old]-o[k, None]
    margin = (contrast*h0).sum(-1)
    slope = (contrast*deriv).sum(-1)
    for t in reversed(range(3, n)):
        ix = k < t
        contrast[ix] = (contrast[ix]*activation[t][ix])@r
    state = np.maximum(drive[:, None]+knots[..., None]*a, 0)
    if audit:
        np.testing.assert_allclose(slope, (contrast*a*(state > 0)).sum(-1), atol=5e-9, rtol=1e-9)
        np.testing.assert_allclose(margin, z[rows[:, None], np.arange(2)[None, :], old]-
                                   z[rows[:, None], np.arange(2)[None, :], k[:, None]], atol=5e-10)
    intercept = margin-(contrast*state).sum(-1)
    intercept[k == n-1] = 0.
    return knots, z.argmax(-1), margin, slope, a, drive, contrast, intercept


def proxy(g, probes, hinge):
    """Low: B beats X. Middle: X beats both B and A. High: A beats X."""
    knots, _, margin, slope, a, drive, contrast, intercept = probes
    r = np.arange(len(g.x))
    i, j, k = g.idx.T
    ends = np.column_stack((g.x[r, k], knots, np.full(len(r), h.HIGH)))
    if hinge:
        root = np.divide(-drive, a, out=np.zeros_like(drive), where=a != 0)
        cuts = np.clip(np.sort(root)[:, None, :], ends[:, :-1, None], ends[:, 1:, None])
        x = np.concatenate((ends[:, :-1, None], cuts, ends[:, 1:, None]), axis=2)
        h0 = np.maximum(drive[:, None, None]+x[..., None]*a, 0.)
        score = np.einsum("rbpd,rud->rbpu", h0, contrast)+intercept[:, None, None]
    else:
        x = np.stack((ends[:, :-1], ends[:, 1:]), -1)
        score = margin[:, None, None]+(x[..., None]-knots[:, None, None])*slope[:, None, None]
    left, right = x[:, :, :-1], x[:, :, 1:]
    lo, hi = left.copy(), right.copy()
    valid = left < right
    for t, old in enumerate((j, i)):
        band = slice(t, t+2)
        sign = np.array([1., -1.]) if t == 0 else np.array([-1., 1.])
        y = score[:, band, :, t]*sign[None, :, None]
        p, q = y[:, :, :-1], y[:, :, 1:]
        ties = (old-k)[:, None, None]*sign[None, :, None] < 0
        valid[:, band] &= (p > 0) | (q > 0) | ((p == 0) & (q == 0) & ties)
        ratio = np.divide(p, p-q, out=np.zeros_like(p), where=(p != q))
        root = left[:, band]+(right[:, band]-left[:, band])*ratio
        lo[:, band] = np.where((p < 0) & (q > 0), np.maximum(lo[:, band], root), lo[:, band])
        hi[:, band] = np.where((p > 0) & (q < 0), np.minimum(hi[:, band], root), hi[:, band])
    row, b, j = np.nonzero(valid & (lo < hi))
    l, u = lo[row, b, j], hi[row, b, j]
    if not len(row):
        return np.empty((0, 4))
    end = np.r_[((row[1:] != row[:-1]) | (b[1:] != b[:-1]) | (u[:-1] != l[1:])), True]
    begin = np.r_[True, end[:-1]]
    row, b, l, u = row[begin], b[begin], l[begin], u[end]
    f = ndtr(ends[row, 0])
    cuts = np.column_stack((np.zeros(len(r)), g.widths[:, 0], 1-g.widths[:, 2], np.ones(len(r))))
    y = np.where(l == ends[row, b], cuts[row, b], (ndtr(l)-f)/(h.TOP-f))
    z = np.where(u == ends[row, b+1], cuts[row, b+1], (ndtr(u)-f)/(h.TOP-f))
    return np.column_stack((row, b, y, z))[y < z]


def evaluate(w, g, c, audit):
    full, leaders, *_ = winners(w, g)
    f = c.intersect(full)
    probes = anchors(w, g, audit)
    tangent, hinge = [c.intersect(proxy(g, probes, use_hinge)) for use_hinge in (False, True)]
    r, b, group = c.row, c.band, c.group
    k = g.idx[r, 2]
    target = g.idx[r, (b+1) % 3]
    tie = probes[1][r]
    bit = (b != 2)*(target == tie[:, 0])+2*(b != 0)*(target == tie[:, 1])
    low = ndtr(g.x[r, k])
    x = lambda u: ndtri(low+(h.TOP-low)*u)
    width = np.digitize(x(c.b)-x(c.a), [.05, .15, .35])
    w2 = c.weight**2
    active = lambda z: (z.p > 1e-11) & (z.p < 1-1e-11)
    orientation = sums(f.cell, (f.left == 0).astype(int)-(f.right == 1).astype(int), len(r))
    variance = lambda z: w2*z.p*(1-z.p)
    correction = lambda code: latin(f, c.weight, 4*group+code)[0]
    values = [variance(f), correction(0), correction(width), correction(bit),
              correction(active(tangent)), correction(active(hinge)), correction(active(f)),
              correction(active(f)*(2+np.rint(orientation).astype(int))),
              w2*f.residual(tangent), w2*f.residual(hinge), variance(tangent), variance(hinge),
              w2*f.residual(c.intersect(leaders))]
    return np.stack([sums(k-2, v, 8) for v in values], 1)


def acquire(pilot):
    results = {}
    for age, small in ((FINAL, False), (2**24, False), (0, False), (FINAL, True)):
        weights = models(age, small)
        layouts = 2 if pilot else (128 if age == FINAL and not small else 32)
        a = np.zeros((layouts, 5, 8, len(KEYS)))
        for j in range(layouts):
            for side in range(1 if small else 2):
                seed = [5487799 if pilot else 5487600, j, side]
                g = small_grid(seed) if small else large(seed, side)
                c = cells(g, 5 if small else h.POINTS[g.idx[:, 2]-2])
                mix = 1. if small else (1/6, 5/6)[side]
                for s, w in enumerate(weights):
                    a[j, s] += mix**2*evaluate(w, g, c, j == 0)
        results[f"{age}_{int(small)}"] = a
        print("anchors", age, small, a.shape, flush=True)
    if not pilot:
        np.savez_compressed(HERE/"local.npz", **results)


def score():
    from score import bounds
    print("Ratios to independent jitter", KEYS[1:])
    with np.load(HERE/"local.npz") as z:
        for key in z.files:
            a = z[key]
            print("age_small", key)
            m = a.mean((0, 1))
            for k, row in enumerate(m):
                if row[0] > 0:
                    print(k+3, (row[1:]/row[0]).round(5))
            row = m.sum(0)
            print("pooled", (row[1:]/row[0]).round(5))
            def contrasts(x):
                return np.stack((x[..., 9]/x[..., 8], x[..., 3]/x[..., 2]), -1)
            print("Rarrival/Rtangent, Vtie/Vwidth joint 95%",
                  bounds(a.sum(2).mean(1), contrasts, 5489010)[0].round(5))


if __name__ == "__main__":
    if sys.argv[1] == "local-score":
        score()
    else:
        acquire(sys.argv[1] == "local-pilot")
