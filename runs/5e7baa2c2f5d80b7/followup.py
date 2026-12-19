"""Post hoc separation of noise in Rkk from noise elsewhere. Independent convergence check."""
from itertools import pairwise
from pathlib import Path
import sys

import numpy as np

from diagnose import shocks
from field import polar
from recount import sides
from report import summarize


def split(knots, a, b, c, f, d, e):
    for lo, hi in pairwise(sorted(set(knots))):
        t = (lo+hi)/2
        x, y = np.cos(t), np.sin(t)
        p = d*(c*x+a*y > 0)
        q = e*(f*x+b*y > 0)
        A, C = p*a+q*b, p*c+q*f
        K = np.hypot(A, C)
        if K <= 4:
            continue
        zero = np.arctan2(-C, A)
        for root in (zero, zero-np.pi, zero+np.pi):
            for level in (0., .5, 2., 8., 32.):
                for point in (root-level/K, root+level/K):
                    if lo < point < hi:
                        knots.append(point)
    return knots


def compare(z, diag, extra):
    truth = extra["reference"]
    g, f, _, old = diag["angular"].T
    print("\nPost hoc quadrature cross-check. At each original H forecast endpoint, insert logit roots")
    print("and nearby boundaries. Compare direct 24/72 to 40/112 angular/radial rules.")
    for name, ref in [("lower order", truth[:, 0]), ("unsplit 320", old), ("forecast GL4", g),
                      ("near-root GL4", f)]:
        error = abs(ref-truth[:, 1])
        print(name, "MAE, max, signs correct", error.mean(), error.max(), sum(ref*truth[:, 1] > 0))
    y = sides(extra["sim"])
    prev = sides(diag["sampled"])
    np.testing.assert_array_equal(y[:len(prev), [0, 1, 4]], prev[:, [0, 1, 5]])
    print("Common controls reproduce first panel. Self noise is Rkk on the other unit.")
    for i in range(0, len(y), 128):
        labels = z["sectors"][i:i+128, 3, 0]
        hit = (y[i:i+128] == labels[:, None]).astype(float)
        print("Panel", i, "N", len(hit), "actual both", (labels == 0).sum())
        print("Correct strict sets. Mean, all, Rkk, all except Rkk, full k row", hit.sum(0).astype(int))
        summarize({"Rkk alone vs mean": hit[:, 2]-hit[:, 0], "all vs omitting Rkk": hit[:, 1]-hit[:, 3],
                   "row k vs Rkk alone": hit[:, 4]-hit[:, 2], "all vs always both": hit[:, 1]-(labels == 0)})


if __name__ == "__main__":
    folder, output, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    z = dict(np.load(folder/"evidence.npz"))
    w = np.load(folder/"supplement.npz")["horizon"][:, 1]
    diag = dict(np.load(folder/"diagnostics.npz"))
    reference = np.array([[polar(point, j, p, a, b, split)[1] for a, b in [(24, 72), (40, 112)]]
                          for point, (_, _, j, p, _) in zip(w, z["meta"])])
    sim, last = shocks(z, n, True)
    extra = dict(reference=reference, sim=sim, last=last)
    np.savez_compressed(output, **extra)
    compare(z, diag, extra)
