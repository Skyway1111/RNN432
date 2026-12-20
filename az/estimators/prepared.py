"""Resident AVX-512 float32 evaluation of the point or hybrid schedule."""

import ctypes as ct
from functools import cache

import numpy as np

from az import native
from az.estimators import flow, hybrid

P = ct.c_void_p
I = ct.c_int


@cache
def _functions():
    pack = native.kernel(
        __file__, "pack", (P, I, I, I, P, P, P, P, P, P), *flow.FLAGS, result=ct.c_long
    )
    run = native.kernel(__file__, "query", (P, P, P, P, P, P, I), *flow.FLAGS, result=ct.c_long)
    return pack, run


def _pack(q):
    x, idx, _, weight, tilt = q.grid
    n = len(x)
    data = x, idx, weight, tilt, q.spec, q.trial
    types = float, np.int32, float, float, np.int32, float
    if x.shape != (n, 10) or idx.shape != (n, 3) or weight.shape != tilt.shape or weight.shape != (n,):
        raise ValueError("invalid schedule")
    if q.spec is not None and (q.spec.shape != (n, 2) or q.trial.shape != (q.spec[:, 0].sum(), 3)):
        raise ValueError("invalid point counts")
    for a, dtype in zip(data, types):
        if a is not None and (a.dtype != dtype or not a.flags.c_contiguous or not np.isfinite(a).all()):
            raise ValueError("expected finite contiguous arrays")
    # Eight arrival groups each need up to 15 padding lanes.
    trials = 0 if q.trial is None else len(q.trial)
    out = np.zeros(4 + 4 * n + 14 * (n + 120) + 3 * (trials + 120 * 9), np.float32)
    pack, _ = _functions()
    end = pack(
        out.ctypes.data, n, q.cap, q.setup, *(None if a is None else a.ctypes.data for a in data)
    )
    if not 0 < end <= len(out):
        raise ValueError("unsupported layout")
    out.flags.writeable = False
    return out[:end]


class Prepared:
    """Build once. The budget selects the active-column cutoff, not a physical SIMD work limit."""

    def __init__(self, budget, *, seed=5310000, integrate=False):
        if int(budget) != budget or not 900_000 <= budget <= 310_000_000:
            raise ValueError("expected an integer schedule budget between 900000 and 310000000")
        cap = int(budget)
        if integrate:
            early, late = hybrid.layout(cap, seed)
            self._lines = _pack(late)
        else:
            early = hybrid.all_points(cap, seed)
            self._lines = None
        self._points = _pack(early)
        self.rows = len(early.grid.x) + (len(late.grid.x) if integrate else 0)

    def measure(self, w):
        """Accuracy, active cutoff charge, complete rows and total proposed rows."""
        w = flow.weights(w)
        if not np.isfinite(w).all():
            raise ValueError("expected finite weights")
        z = np.zeros((2, 4))
        _, run = _functions()
        lines = None if self._lines is None else self._lines.ctypes.data
        ns = run(w.ctypes.data, self._points.ctypes.data, lines, z.ctypes.data, None, None, 0)
        if ns < 0 or not np.isfinite(z).all():
            raise ArithmeticError("native sweep failed, exhausted knots or ran out of rows")
        score = hybrid.combine(*z)[0] if lines is not None else z[0, 0]
        return float(score), int(z[:, 1].sum()), int(z[:, 2].sum()), self.rows

    def __call__(self, w):
        """Return the estimated probability that the network picks the runner-up."""
        return self.measure(w)[0]
