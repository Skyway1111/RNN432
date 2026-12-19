"""Single discarded coordinate vs all. Efron-Stein degree of one-hot decisions."""

import numpy as np
from learn import TIMES, key
from measure import MAIN, logits, panel
from report import CELLS, Results, row

from az.field import unpack


def hybrids(n, k, base):
    x, _, edits = panel(n, base)
    y = edits[f"D{k}"][1]
    i = np.arange(len(x))
    rng = np.random.default_rng(952160 + n + (base - MAIN))
    # Select by position in the discarded set, independent of both redraws.
    discarded = np.sort(x[:, :k].argsort(1)[:, :-2], axis=1)
    j = discarded[i, rng.integers(k - 2, size=len(i))]
    b, c = x.copy(), y.copy()
    b[i, j], c[i, j] = y[i, j], x[i, j]
    for v in (b, c, y):
        assert np.array_equal(x.argsort(1)[:, -2:], v.argsort(1)[:, -2:])
    return x, b, c, y


def moments(w, samples):
    a, b, c, d = [logits(w, v).argmax(1) for v in samples]
    one = ((a != b).mean() + (c != d).mean()) / 2
    rest = ((a != c).mean() + (b != d).mean()) / 2
    both = ((a != d).mean() + (b != c).mean()) / 2
    assert one + rest >= both - 1e-14
    return np.array([one, rest, both])


def degree(directory, base, source):
    stats = Results(directory / f"metrics{base}.npz")
    print(
        "Exploratory one-coordinate substitution. PCG64",
        952160 + (base - MAIN),
        "+n. Symmetric four corners.",
    )
    print("  d n k arm t  one all-but-one all mean-degree order-one-share")
    totals = {}
    with np.load(source / "states.npz") as states:
        for d, n in CELLS:
            for k in sorted({n, max(3, n - 1)}):
                samples = hybrids(n, k, base)
                for a, t in [("N", 4096), ("L", 4096)] + (
                    [("N", 1024), ("N", 2048), ("N", 8192)] if base == MAIN else []
                ):
                    if k == 3:
                        one = both = stats.mean(stats.at(d, n, a, t, "D3"))
                        rest = np.zeros_like(one)
                    else:
                        params = states[key(d, n, a)][:, TIMES.index(t)]
                        vals = np.stack([moments(unpack(v.astype(float), d, n), samples) for v in params])
                        one, rest, both = (stats.b @ vals).T
                    deg = (k - 2) * one / both
                    first = (k - 2) * (both - rest) / both
                    print(" ", d, n, k, a, t, *(f"{v[0]:.5f}" for v in (one, rest, both, deg, first)))
                    if k == n and t == 4096 and a == "N":
                        totals[d, n] = (one, both, deg, first)
    for d in (4, 16):
        one, all10, deg, first = totals[d, 10]
        small, all3, _, _ = totals[d, 3]
        row(f"d{d} half full gap - one gap n10 vs n3", 0.5 * (all10 - all3) - (one - small), over=0)
        row(f"d{d} n10 vs n3 one gap", one - small)
        row(f"d{d} n10 mean degree", deg, over=1.25)
        row(f"d{d} n10 degree-one share", first, under=0.80)
