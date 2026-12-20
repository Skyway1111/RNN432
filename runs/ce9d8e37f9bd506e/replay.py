"""Freeze conditional forecasts before direct evaluation with new point lotteries."""
import hashlib
import sys

import numpy as np

from az import field
from az.estimators import hybrid as h, refine
from check import forward
from geometry import cells, latin, masses, models, small_grid, winners
from study import FINAL, HERE

CAPS = (2160000, 8640000)
LAYOUTS = 64
DRAWS = 32


def layouts(small, limit):
    if small:
        for i in range(limit):
            yield i, 0, small_grid([5486100, i])
    else:
        for i in range(limit):
            for j, cap in enumerate(CAPS):
                for side, q in enumerate(h.layout(cap, 5484000+i)):
                    yield i, j*2+side, q.grid


def forecast(small, pilot=False):
    size, columns = (128, 1) if small else (LAYOUTS, 4)
    if pilot:
        size = 1
    estimates = np.empty((size, columns, 5, 3))
    worst = 0.
    weights = models(FINAL, small)
    for i, j, g in layouts(small, size):
        count = 5 if small else h.POINTS[g.idx[:, 2]-2]
        c = cells(g, count)
        for s, w in enumerate(weights):
            full = winners(w, g, False)[0]
            total = masses(full, len(g.x))
            if not small:
                ref = refine.sweep(field.unpack(w, 16, 10), g.x, g.idx, h.HIGH)
                worst = max(worst, np.max(abs(total-ref[:, :3])))
            integral = 1-np.average((1-total.sum(1))*g.tilt, weights=g.weight)
            f = c.intersect(full)
            I = np.sum(c.weight**2*f.p*(1-f.p))
            V = latin(f, c.weight, c.group)[0].sum()
            estimates[i, j, s] = integral, V, I
    assert worst < 1e-8
    print("small" if small else "large", "predictions", estimates.shape,
          "sha256", hashlib.sha256(estimates.tobytes()).hexdigest(), "max sweep diff", worst,
          flush=True)
    if not pilot:
        np.save(HERE/("forecast-small.npy" if small else "forecast-large.npy"), estimates)
    return estimates


def replay(small, pilot=False):
    weights = models(FINAL, small)
    fresh = forecast(small, True) if pilot else np.load(HERE/("forecast-small.npy" if small else "forecast-large.npy"))
    out = np.empty((*fresh.shape[:3], 2 if pilot else DRAWS))
    for i, j, g in layouts(small, len(fresh)):
        count = 5 if small else h.POINTS[g.idx[:, 2]-2]
        for s, w in enumerate(weights):
            rng = np.random.default_rng([5485999 if pilot else 5485000+small, i, j, s])
            for t in range(out.shape[-1]):
                spec, trial = h.trials(g.x, g.idx, g.widths, rng, count, .65, "edge")
                if small:
                    rows = np.repeat(np.arange(len(g.x)), spec[:, 0])
                    # Direct NumPy forward and actual order-statistic target.
                    from scipy.special import ndtr
                    hit = forward(w, g, rows, ndtr(trial[:, 0])/h.TOP)
                    m = np.bincount(rows, trial[:, 2]*hit, minlength=len(g.x))
                else:
                    m = h.points(w, g.x, spec, trial)[:, 0]
                out[i, j, s, t] = 1-np.average((1-m)*g.tilt, weights=g.weight)
    if not pilot:
        np.save(HERE/("realized-small.npy" if small else "realized-large.npy"), out)
    print("small" if small else "large", "draws", out.shape,
          "sha256", hashlib.sha256(out.tobytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    for small in (False, True):
        if sys.argv[1] == "forecast":
            forecast(small)
        elif sys.argv[1] == "pilot":
            # Smoke only on algebraic solver. No fresh lottery outcomes before the lock.
            forecast(small, True)
        else:
            replay(small)
