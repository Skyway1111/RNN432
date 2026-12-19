"""Any K-state cut-nine encoder, arbitrary decoder. Collision lower bound."""

import numpy as np
from scipy.special import betaincinv

from curves import load, NAMES


def dispersed(c):
    mass = np.zeros((len(c.p), 10))
    np.add.at(mass, (np.arange(len(mass))[:, None], c.y), np.diff(c.p, axis=1, prepend=0.0))
    return (mass >= 0.01).sum(axis=1) >= 3


def collisions(seed, n, names=NAMES):
    r = np.exp2(np.arange(-112, -7) / 8)
    delta = 0.05 / (6 * (1 + 2 * len(r)))
    print(f"EXPLORATORY PCG64={seed} n={n} independent prefix pairs, unrestricted finite-state lower.")
    print(
        "Simultaneous 95% one-sided binomial inversion, all/subset,",
        f"{len(r)} radii 2^(j/8) j=-112..-8 and six models.",
    )
    bits = np.arange(26)
    for name in names:
        rng = np.random.default_rng(seed)
        model = load(name)
        total = 0
        counts = np.zeros((2, len(r)), dtype=int)
        for start in range(0, n, 16384):
            x = rng.normal(size=(2, min(n - start, 16384), 9))
            a, b = map(model.responses, x)
            d = a.distance(b)
            subset = dispersed(a)
            total += subset.sum()
            for target, vals in zip(counts, [d, d[subset & dispersed(b)]]):
                target += np.searchsorted(np.sort(vals), 2 * r, side="right")
        p = np.ones_like(counts, dtype=float)
        k = counts[counts < n]
        p[counts < n] = betaincinv(k + 1, n - k, 1 - delta)
        frac = betaincinv(total, n - total + 1, delta) if total else 0.0
        assert (p >= counts / n - 1e-13).all() and frac <= total / n
        tails = np.array([1.0, frac])[:, None, None] - np.sqrt((2.0 ** bits[:, None]) * p[:, None, :])
        # Each right endpoint lower-bounds Pr[error>u] on the whole interval to its left.
        bounds = np.maximum(tails.max(axis=0), 0) @ np.diff(r, prepend=0.0)
        print(
            name,
            "subset",
            total,
            f"LCB={frac:.5f}",
            "collisions [r=1/512,1/128,1/32,1/8]",
            counts[:, [40, 56, 72, 88]].tolist(),
        )
        print(
            "  risk LB % for b=4..16",
            np.round(100 * bounds[4:17], 4),
            "min bits at target 5/1/.5/.1%",
            *(int((bounds > e).sum()) for e in (0.05, 0.01, 0.005, 0.001)),
            flush=True,
        )
