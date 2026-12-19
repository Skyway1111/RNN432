"""Exact rank of the entire last-token winner map near a sampled dyadic prefix."""

from fractions import Fraction
from math import gcd

import numpy as np
from scipy.special import log_ndtr

from curves import load, NAMES
from measure import wilson
from proof import integers


def switches(w, x):
    ins, wh, wo = w
    # q = z * units. Integer final preactivation = b + q*v.
    scale = max(float(a).as_integer_ratio()[1] for a in x)
    u = np.array([int(a * scale) for a in x], dtype=object)
    basis = np.zeros((16, 9), dtype=object)
    for k in range(9):
        basis = wh @ basis
        basis[:, k] = ins[k]
        pre = basis @ u
        assert all(pre != 0)
        basis[pre < 0] = 0
    basis = wh @ basis
    b, v = basis @ u, ins[0]
    assert all(v != 0)
    units = scale * (ins[9][0] // v[0])
    num, den = -b * np.sign(v), abs(v)
    knots = [Fraction(n, d) for n, d in zip(num, den)]
    assert len(set(knots)) == 16
    scores = np.maximum(0, den[:, None] * b + num[:, None] * v) @ wo.T
    assert ((scores == scores.max(axis=1)[:, None]).sum(axis=1) == 1).all()
    on = v < 0
    left, right = wo @ (v * on), wo @ (v * ~on)
    assert (left == left.min()).sum() == (right == right.max()).sum() == 1
    i = left.argmin()
    for k in sorted(range(16), key=knots.__getitem__) + [None]:
        j = scores[k].argmax() if k is not None else right.argmax()
        if i != j:
            a, s = wo @ (b * on), wo @ (v * on)
            # At the crossing of endpoint winners, either they switch or an
            # intermediate class dominates. Recurse in strictly increasing slope.
            stack = [(i, j)]
            while stack:
                p, q = stack.pop()
                num, den = a[p] - a[q], s[q] - s[p]
                assert den > 0
                y = a * den + s * num
                c = y.argmax()
                if y[c] > y[p]:
                    stack.extend([(c, q), (p, c)])
                else:
                    assert (y == y[p]).sum() == 2
                    gap = b * den + v * num
                    assert all(gap != 0) and (gap > 0).tolist() == on.tolist()
                    yield Fraction(num, den * units), ((wo[p] - wo[q]) * on) @ basis
        i = j
        if k is not None:
            on[k] = ~on[k]


def thresholds(w, x, numerical):
    roots = list(switches(w, x))
    assert all(abs(r) not in (2, 3, 4, 8) for r, _ in roots)
    z = [float(k) for k, _ in roots]
    np.testing.assert_allclose(z, numerical[np.isfinite(numerical)], rtol=2e-9, atol=2e-9)
    pivots = {}
    for root, row in sorted(roots, key=lambda a: abs(a[0])):
        for k, basis in pivots.items():
            row = row * basis[k] - basis * row[k]
            g = gcd(*row)
            if g > 1:
                row //= g
        if any(row):
            pivots[next(i for i, v in enumerate(row) if v)] = row
            yield abs(root)
            if len(pivots) == 9:
                return


def local(seed, n, names=NAMES):
    print(f"EXPLORATORY exact dyadic local dimension t9 same PCG64={seed + 149} n={n}.")
    print("Histogram ranks 0..9 for |z|<B. Strict upper-envelope checks include both rays.")
    x = np.random.default_rng(seed + 149).normal(size=(n, 9))
    for name in names:
        model = load(name)
        w = integers(model)
        curves = model.curves(model.offset(x), roots=True)
        rows = [list(thresholds(w, u, z)) for u, z in zip(x, curves.z)]
        for B in (2, 3, 4, 8, None):
            assert all(B not in row for row in rows)
            ranks = np.array([sum(B is None or r < B for r in row) for row in rows])
            print(
                name,
                f"B={B or 'inf'}",
                np.bincount(ranks, minlength=10),
                "P(rank<=2)",
                wilson(ranks <= 2),
                "P(rank=9)",
                wilson(ranks == 9),
            )
        peak = [float(row[-1]) for row in rows if len(row) == 9]
        if peak:
            bounds = np.quantile(peak, [0, 0.5, 0.95])
            print(
                "  Where full, least B for rank9 min,median,p95",
                np.round(bounds, 5),
                "log10 Gaussian outside",
                np.round((log_ndtr(-bounds) + np.log(2)) / np.log(10), 3),
                flush=True,
            )
