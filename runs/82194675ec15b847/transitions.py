"""Trace the registered signed changes through both checkpoints on identical twins."""
import sys

import numpy as np

from az.panel import choices
from independent import delta
import audit

STATES = ("same max", "same second", "neither", "one", "opposite")


def classify(c, a, b):
    return np.where(c == a, 1, np.where(c == b, -1, 0))


def trace(ws, idx, n=audit.PAIRS):
    seed = 5122100+idx
    x, other = np.random.default_rng(seed).standard_normal((2, n, 10))
    y, actual = choices(ws, x)
    mats = []
    for k in audit.RANGE:
        alt = x.copy()
        alt[:, k] = other[:, k]
        u, target = choices(ws, alt)
        a, b, first = delta(x, k)
        q, r = classify(y, a, b), classify(u, a, b)
        switch = q*r == -1
        state = np.select([(q+r) == 2, (q+r) == -2, (q == 0) & (r == 0), switch],
                          [0, 1, 2, 4], default=3)
        val = (first-delta(alt, k)[2])*(q-r)/4
        joint = switch & (y == actual) & (u == target)
        labels = 5*state[0]+state[1]
        def aggregate(score):
            return np.bincount(labels, weights=score, minlength=25).reshape(5, 5)/n
        measures = [aggregate(None)]
        for v in (val, val*switch, val*joint):
            measures += [aggregate(v[0]), aggregate(v[1])]
        mats.append(measures)
    return dict(cells=np.array(mats))


def validate(cells, main):
    before, after = cells[:, :, 1::2].sum((-2, -1)), cells[:, :, 2::2].sum((-2, -1))
    measurements = np.stack([before, after], 1)
    reference = main["twin"][:, :, 0][:, :, :, [0, 1, 3]]
    np.testing.assert_allclose(measurements, reference, rtol=0, atol=2e-13)
    np.testing.assert_allclose(cells[:, :, 0].sum((-2, -1)), 1, atol=1e-14)
    print("Max |SIMD matrix totals minus NumPy V,X,C|", abs(measurements-reference).max())


if __name__ == "__main__":
    g = sys.argv[1]
    audit.execute(g, trace, "transitions")
    with np.load(audit.HERE/("transitions"+g+".npz")) as z, np.load(audit.HERE/("main"+g+".npz")) as m:
        validate(z["cells"], m)
