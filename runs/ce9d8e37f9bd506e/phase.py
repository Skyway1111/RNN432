"""Count hundreds of thousands of possible cuts without materializing empty cells."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az.estimators import hybrid as h
from geometry import cells, models, small_grid, winners
from study import FINAL, HERE, large

SIZES = [4, 8, 16, 32, 64, 256, 1024, 4096, 65536, 1048576]


def apportion(q, count):
    # Final counts m satisfy m-1 <= d*q < m+1/2 for a common divisor multiplier d.
    # Therefore d>C-3. Start below every final count and finish in at most five rounds.
    c = np.maximum(1, np.floor(q*(count-3)).astype(int))
    while True:
        i = np.flatnonzero(c.sum(1) < count)
        if not len(i):
            break
        best = (q[i]**2/(c[i]*(c[i]+1))).argmax(1)
        c[i, best] += 1
    assert np.all(c.sum(1) == count)
    return c


def series(g, full, audit, sizes=SIZES):
    row, band = np.repeat(full[:, :2].astype(int), 2, axis=0).T
    bounds = np.column_stack((np.zeros(len(g.x)), g.widths[:, 0], 1-g.widths[:, 2], np.ones(len(g.x))))
    y = full[:, 2:].ravel()
    jump = np.tile([1., -1.], len(full))
    first, last = bounds[row, band], bounds[row, band+1]
    keep = (y > first) & (y < last)
    row, b, y, jump, first, last = [x[keep] for x in (row, band, y, jump, first, last)]
    if not len(y):
        return np.zeros((len(sizes), 10))
    q = last-first
    u = (y-first)/q
    w2 = (g.tilt[row]*g.weight[row]/g.weight.sum())**2
    lo = ndtr(g.x[row, g.idx[row, 2]])
    physical = ndtri(lo+(h.TOP-lo)*y)

    def warp(t):
        return t+.65*t*(1-t)*np.where(b == 0, 1., np.where(b == 1, 2*t-1, -1.))

    low, high = np.zeros_like(u), np.ones_like(u)
    for _ in range(52):
        t = (low+high)*.5
        below = warp(t) < u
        low, high = np.where(below, t, low), np.where(below, high, t)
    slope = 1+.65*np.where(b == 0, 1-2*t, np.where(b == 1, 6*t*(1-t)-1, 2*t-1))
    limit = w2*slope**2/6
    output = []
    for count in sizes:
        m = apportion(g.widths, count)[row, b]
        j = np.minimum((m*t).astype(int), m-1)
        a, c = warp(j/m), warp((j+1)/m)
        size = (c-a)*q
        phase = np.clip((u-a)/(c-a), 0., 1.)
        weight = w2*(size*count)**2
        width_gap = limit-weight/6
        phase_gap = weight*(1/6-phase*(1-phase))
        # Pair kernel for ordered jumps. The signed prefix stops at the current cell.
        key = (3*row+b)*count+j
        origin = np.maximum.accumulate(np.where(np.r_[True, np.diff(key) != 0], np.arange(len(key)), 0))
        prefix = np.r_[0., (jump*phase).cumsum()[:-1]]
        cross = 2*weight*(prefix-prefix[origin])*jump*(1-phase)
        value = np.sum(weight*phase*(1-phase)+cross)
        correction = w2*np.minimum(slope**2/6, count*slope*np.minimum(y-first, last-y))
        if audit and count <= 64:
            np.testing.assert_array_equal(apportion(g.widths, count), h.divide(g.widths, np.full(len(g.x), count)))
            grid = cells(g, count)
            f = grid.intersect(full)
            actual = np.sum((grid.weight*count)**2*f.p*(1-f.p))
            np.testing.assert_allclose(value, actual, atol=1e-12, rtol=1e-9)
        tail = (b == 2) & (physical > 3.)
        output.append([limit.sum(), value, width_gap.sum(), phase_gap.sum(), -cross.sum(),
                       phase_gap[tail].sum(), phase_gap[(b == 2) & ~tail].sum(),
                       phase_gap[b == 0].sum(), correction.sum(), limit[tail].sum()])
    return np.array(output)


def acquire(pilot):
    data = {}
    for small in (False, True):
        w = models(FINAL, small)
        repeats = 2 if pilot else 96
        a = np.zeros((repeats, 5, len(SIZES), 10))
        for i in range(repeats):
            for side in range(1 if small else 2):
                seed = [5487599 if pilot else 5487500, i, side]
                g = small_grid(seed) if small else large(seed, side)
                for s, model in enumerate(w):
                    exact = winners(model, g, False)[0]
                    factor = 1. if small else (1/6, 5/6)[side]
                    a[i, s] += series(g, exact, i == 0)*factor**2
        data["small" if small else "large"] = a
        print("phase", small, a.shape, "audit passed", flush=True)
    if not pilot:
        np.savez_compressed(HERE/"phase.npz", **data)


def score():
    from score import bounds
    with np.load(HERE/"phase.npz") as z:
        for key in z.files:
            a = z[key]
            x = a.mean((0, 1))*(128 if key == "small" else 960)
            np.testing.assert_allclose(x[:, 0]-x[:, 1], x[:, 2:5].sum(1), atol=1e-12)
            print(key, "C N*C^2 times [limit observed width-gap phase-gap collision-gap",
                  "phase-top>3 phase-top<=3 phase-bottom boundary-cap limit-top>3]")
            for count, row in zip(SIZES, x):
                print(count, *("%.7f" % v for v in row))

            def contrasts(y):
                r, s = y[..., 4, :], y[..., -2, :]
                return np.stack((r[..., 5]/(r[..., 0]-r[..., 1]), s[..., 0]/s[..., 1],
                                 r[..., 8]/r[..., 1]), -1)
            ci, _ = bounds(a.mean(1), contrasts, 5489009)
            print("95% simultaneous, top>3 phase/gen gap at 64; limit/observed at 65536; boundary-cap/obs at 64")
            print(ci.round(6))


if __name__ == "__main__":
    if sys.argv[1] == "phase-score":
        score()
    else:
        acquire(sys.argv[1] == "phase-pilot")
