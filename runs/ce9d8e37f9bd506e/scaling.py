"""Switch localization, phase prediction and finite-count bounds."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az.estimators import hybrid as h
from geometry import cells, latin, models, small_grid, sums, winners
from study import FINAL, HERE, large

COUNTS = [0, 4, 8, 12, 16, 24, 32, 64]
METRICS = ("I", "V", "single-sum", "uniform-phase", "finite-upper", "asymptotic", "no-bend",
           "near05", "near10", "some10", "near20", "short-near10", "edge-weight", "switches", "collision")


def coefficient(g, runs, bend=.65):
    """Limiting C^2 I when fractional positions of distinct interior switches become uniform."""
    row, band = runs[:, :2].astype(int).T
    bounds = np.column_stack((np.zeros(len(g.x)), g.widths[:, 0], 1-g.widths[:, 2], np.ones(len(g.x))))
    j = np.repeat(row, 2)
    b = np.repeat(band, 2)
    y = runs[:, 2:].ravel()
    keep = (y > bounds[j, b]) & (y < bounds[j, b+1])
    j, b, y = j[keep], b[keep], y[keep]
    u = (y-bounds[j, b])/g.widths[j, b]
    # Invert each monotone warp. Minimum derivative is 1-bend > 0.
    lo, hi = np.zeros_like(u), np.ones_like(u)
    for _ in range(36):
        t = (lo+hi)*.5
        phi = t + bend*t*(1-t)*np.where(b == 0, 1., np.where(b == 1, 2*t-1, -1.))
        lo = np.where(phi < u, t, lo)
        hi = np.where(phi < u, hi, t)
    derivative = 1+bend*np.where(b == 0, 1-2*t, np.where(b == 1, 6*t*(1-t)-1, 2*t-1))
    w = g.tilt[j]*g.weight[j]/g.weight.sum()
    return np.sum((derivative*w)**2)/6, np.sum(w*w)/6


def positions(f):
    i = np.repeat(f.cell, 2)
    t = np.column_stack((f.left, f.right)).ravel()
    interior = (t > 0) & (t < 1)
    return i[interior], t[interior]


def table(g, c, runs, limit):
    f = c.intersect(runs)
    n = len(f.p)
    i, t = positions(f)
    d = c.weight**2*f.p*(1-f.p)
    v = latin(f, c.weight, c.group)[0].sum()
    row = c.row[i]
    a, b, k = g.idx[row].T
    lo = ndtr(g.x[row, k])
    u = c.a[i]+t*(c.b[i]-c.a[i])
    val = ndtri(lo+(h.TOP-lo)*u)
    distance = np.minimum(abs(val-g.x[row, a]), abs(val-g.x[row, b]))
    near = np.full(n, np.inf)
    far = np.zeros(n)
    np.minimum.at(near, i, distance)
    np.maximum.at(far, i, distance)
    w2 = c.weight[i]**2
    one = sums(i, w2*t*(1-t), n)
    if np.any(one+1e-17 < d):
        raise ArithmeticError("crossing upper bound")
    q = g.widths[c.row, c.band]
    return np.array([d.sum(), v, one.sum(), w2.sum()/6, w2.sum()/4, *limit,
                     d[far < .05].sum(), d[far < .10].sum(), d[near < .10].sum(),
                     d[far < .20].sum(), d[(q < .1) & (far < .10)].sum(),
                     d[c.group % 4 != 0].sum(), len(i)/len(g.x), d[sums(i, np.ones(len(i)), n) > 1].sum()])


def acquire(pilot):
    result = {}
    for small, age in ((False, FINAL), (False, 0), (True, FINAL), (True, 0)):
        weights = models(age, small)
        repeats = 2 if pilot else (96 if age == FINAL else 32)
        a = np.zeros((repeats, 5, len(COUNTS), len(METRICS)))
        for j in range(repeats):
            for side in range(1 if small else 2):
                seed = [5487499 if pilot else 5487300, int(small), j, side]
                g = small_grid(seed) if small else large(seed, side)
                full = [winners(w, g, False)[0] for w in weights]
                limit = [coefficient(g, r) for r in full]
                for z, count in enumerate(COUNTS):
                    num = count or (5 if small else h.POINTS[g.idx[:, 2]-2])
                    c = cells(g, num)
                    for s in range(5):
                        values = table(g, c, full[s], limit[s])
                        mix = 1. if small else (1/6, 5/6)[side]
                        values[-2] /= mix
                        a[j, s, z] += values*mix**2
            if (j+1) % 32 == 0:
                print("geometry", small, age, j+1, flush=True)
        result[f"{int(small)}_{age}"] = a
    if not pilot:
        np.savez_compressed(HERE/"scaling.npz", **result)


def score():
    from score import bounds
    with np.load(HERE/"scaling.npz") as z:
        for name in z.files:
            a = z[name]
            n = 128 if name[0] == "1" else 960
            m = a.mean((0, 1))
            print("small_age", name, "paired layouts", len(a), "switches per row", m[0, -2])
            print("linear phase prediction N*C^2*I bend and no bend", (n*m[0, 5:7]).round(6))
            print("C, N*I, N*C^2*I, V/I, single-sum/I, phase/I, upper/I, all<.05, all<.1, any<.1, all<.2,",
                  "short&all<.1, edge, multi")
            for count, x in zip(COUNTS, m):
                row = [n*x[0], n*count**2*x[0], *x[1:5]/x[0], *x[7:13]/x[0], x[-1]/x[0]]
                print(count or "production", *(f"{e:.6f}" for e in row))

            def contrasts(x):
                r = x[..., -1, :]
                return np.stack([r[..., 5]/(64**2*r[..., 0]), r[..., 0]/x[..., -2, 0],
                                 r[..., 1]/r[..., 0], x[..., 0, 8]/x[..., 0, 0]], -1)
            ci, critical = bounds(a.mean(1), contrasts, 5489008)
            print("joint four per panel 95%, limit/m64, I64/I32, V64/I64, all-near10/I (production)")
            print(ci.round(6))
            print("per-start limit/m64", contrasts(a.mean(0))[:, 0].round(6))


if __name__ == "__main__":
    if sys.argv[1] == "scaling-score":
        score()
    else:
        acquire(sys.argv[1] == "scaling-pilot")
