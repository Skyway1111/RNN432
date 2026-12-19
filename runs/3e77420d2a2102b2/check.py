"""Certify the first-index argmax of the archived width-2 RNNs."""
from time import perf_counter, process_time

wall, cpu = perf_counter(), process_time()
from fractions import Fraction

import numpy as np


def extrema(wi, wh, wo):
    wi, wh, wo = [np.vectorize(Fraction, otypes=[object])(w) for w in (wi, wh, wo)]
    margins = []
    for x in (-1, 1):
        a = wh @ np.maximum(wi * x, 0)
        # For x1 scaled to +/-1 each gate turns at x2 = -a_i / wi_i.
        # Together with the axes, these rays bound cones of linear margin.
        for y in [0] + [-b / w for b, w in zip(a, wi) if w]:
            margins.append((wo[1] - wo[0]) @ np.maximum(a + wi * y, 0))
        margins.append((wo[1] - wo[0]) @ np.maximum(wi * x, 0))  # (0, +/-1)
    return min(margins), max(margins)


x = np.random.default_rng(314159).standard_normal((4096, 2))
print("ARC M2,2 data/tiny.npz CPU; exact ray margin signs (class 1 minus 0), first tie wins")
print("All real inputs by homogeneity; origin ties. No sampling error in signs.")
print("Cross-check: 4096 shared iid Gaussian pairs, seed 314159, float64. No exclusions.")
print("seed sequences min_sign max_sign sampled_class1 sampled_ties")
with np.load("data/tiny.npz") as archive:
    for seed in (0, 4, 2):
        for n in [0] + [2**i for i in range(20, 31)]:
            wi, wh, wo = (archive[f"s{seed}.{n}.{k}"] for k in ("Wi", "Wh", "Wo"))
            low, high = extrema(wi, wh, wo)
            h = np.zeros_like(x)
            for column in x.T:
                h = np.maximum(h @ wh.T + column[:, None] * wi, 0)
            z = h @ wo.T
            ones = z.argmax(axis=1).sum()
            print(seed, n, np.sign(low), np.sign(high), ones, (z[:, 0] == z[:, 1]).sum())
            assert (ones > 0) == (high > 0)
print("Cross-check failures: 0. No coverage between archived steps.")
print(f"CPU {process_time()-cpu:.4f}s wall {perf_counter()-wall:.4f}s")
