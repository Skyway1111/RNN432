"""Literal 22-bit word for the last-token response. No side information at decode time."""

from itertools import combinations
from math import comb

import numpy as np
from scipy.special import ndtr

from compact import optimal
from curves import Curve, NAMES, load
from measure import mean_ci, wilson

OLD = 81 * comb(258, 2)
THREE = OLD + 1000 * comb(34, 2)
TRIPLE = np.asarray(list(combinations(range(1, 8), 3)))
INDEX = np.full((9, 9, 9), -1)
INDEX[tuple(TRIPLE.T)] = np.arange(len(TRIPLE))
TOTAL = THREE + 10000 * len(TRIPLE)
assert TOTAL <= 2**22


def encode(c):
    """Take only the prefix-dependent response, return the word and diagnostic losses."""
    best = np.full(len(c.p), np.inf)
    word = np.zeros(len(best), np.uint32)
    for q, mode in ((8, 0), (5, 2), (3, 3)):
        loss, _, v = optimal(c, None, q, warp=True, mode=mode)
        d = loss[:, mode or 7]
        if mode == 0:
            old = d.copy()
        use = d < best - 1e-13
        labels = v.y[use].astype(np.int64)
        bins = np.rint((1 - np.sqrt(1 - v.p[use, :-1])) * 2**q).astype(np.int64)
        if mode == 3:
            # A shorter sequence would already be available on the 32-bin grid.
            ix = INDEX[tuple(bins.T)]
            assert (ix >= 0).all()
            code = THREE + 10000 * ix + labels @ [1000, 100, 10, 1]
        else:
            a, b = bins.T
            ix = b * (b + 1) // 2 + a
            if mode:
                code = OLD + 1000 * ix + labels @ [100, 10, 1]
            else:
                code = 81 * ix + labels @ [9, 0, 1]
        word[use], best[use] = code, d[use]
    assert (word < TOTAL).all()
    return word, best, old


def decode(word):
    p = np.ones((len(word), 4))
    y = np.zeros((len(word), 4), np.int32)
    for lo, hi, grid, base in ((0, OLD, 256, 81), (OLD, THREE, 32, 1000), (THREE, TOTAL, 8, 10000)):
        mask = (lo <= word) & (word < hi)
        ix, ids = np.divmod(word[mask].astype(np.int64) - lo, base)
        if lo == THREE:
            bins = TRIPLE[ix]
            y[mask] = ids[:, None] // [1000, 100, 10, 1] % 10
        else:
            b = ((np.sqrt(1 + 8 * ix) - 1) / 2).astype(np.int64)
            bins = np.column_stack([ix - b * (b + 1) // 2, b])
            if lo == 0:
                y[mask, :3] = np.column_stack([ids // 9, np.full(len(ids), 9), ids % 9])
            else:
                y[mask, :3] = ids[:, None] // [100, 10, 1] % 10
        u = bins / grid
        p[mask, : bins.shape[1]] = u * (2 - u)
    return Curve(p, y)


def predict(c, z):
    idx = (ndtr(z)[:, None] > c.p).sum(axis=1)
    return c.y[np.arange(len(idx)), idx]


def verify_codec(seed, n, names=NAMES):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 10))
    print(
        f"FRESH 22-bit test PCG64={seed} n={n} states<={TOTAL}. Exact integrated mass in float64,",
        "independent z direct check per prefix. Simultaneous one-sided 95% risk UB over 6.",
    )
    log = np.log(2 * 6 / 0.05)
    for name in names:
        w = load(name)
        rows = []
        for i in range(0, n, 8192):
            block = x[i : i + 8192]
            u, z = block[:, :9], block[:, 9]
            b = w.offset(u)
            c = w.curves(b)
            word, best, _ = encode(c)
            recovered = decode(word)
            d = c.distance(recovered)
            np.testing.assert_allclose(d, best, atol=1e-12, rtol=0)
            raw = (np.maximum(b + z[:, None] * w.wi, 0) @ w.wo.T).argmax(axis=1)
            assert (raw == predict(c, z)).all()
            wrong = raw != block.argsort(axis=1)[:, -2]
            rows.append(np.stack([d, wrong, raw == predict(recovered, z), word]))
        d, wrong, same, word = np.hstack(rows)
        ub = d.mean() + np.sqrt(2 * d.var(ddof=1) * log / n) + 7 * log / (3 * (n - 1))
        print(
            name,
            "D",
            mean_ci(d, digits=4),
            f"UB={100 * ub:.4f}",
            "counts old/free2/free3",
            np.bincount(np.searchsorted([OLD, THREE], word, side="right"), minlength=3),
            "iid D",
            wilson(same == 0),
            "same on model errors",
            wilson(same[wrong == 1] > 0),
            flush=True,
        )
