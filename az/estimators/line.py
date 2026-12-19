"""Integrate both orderings of a tied pair along a line in Gaussian input space."""

import ctypes as ct
from functools import cache

import numpy as np

from az.estimators import flow
from az.native import F64, I32, INT, kernel

MULT = (2, 4, 8, 16, 24, 48, 72, 144, 288)
CAPS = 900_000 << np.arange(len(MULT))
SEED = 2341123
COUNTERS = (
    "work",
    "faces",
    "tie",
    "watch",
    "shifts",
    "split",
    "same",
    "layers",
    "saved",
    "signs",
    "active",
    "follow",
)
F32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")


@cache
def engine():
    args = (F64, INT, F32, INT, F32, INT, INT, I32, F64, ct.c_void_p)
    return kernel(__file__, "physical", args, *flow.FLAGS)


@cache
def geometry(k, seed=SEED):
    m = MULT[k]
    g = np.zeros((45 * m, 28), np.float32)
    flow.placement("construct", (INT, ct.c_uint, INT, F32))(m, seed, k >= 4, g)
    g.flags.writeable = False
    return g


def schedule(k):
    """Two sets of gap knots, watch thresholds, extrapolation and split rules."""
    low, high = flow.STANDARD
    if k < 3:
        rule = 0.02, 0.01, 0, 0, 1, 0
    elif k == 3:
        rule = 0.02, 0.01, 0.45, 1, 1, 0
    elif k <= 5:
        rule = 0.035, 0.035, 0.5, 3, 0, 0.12
    elif k == 6:
        rule = 0.06, 0.06, 0.5, 3, 0, 0.25
    else:
        low, high = (0.055, 0.19, 0.48, 0.9), (0.03, 0.16, 0.45, 0.9)
        rule = 0.065, 0.065, 0.5, 6, 0, 0.15
    return np.array(
        [*low, *([0] * (6 - len(low))), *high, *([0] * (6 - len(high))), len(low), *rule, 0, 1], np.float32
    )


def eval_set(w, k, *, refine=True, recheck=True, trace=False, rays=False):
    """Evaluate a stack of 432-weight models at the kth doubling budget."""
    if not 0 <= k < len(MULT) or w.shape[-1] != 432:
        raise ValueError("expected level 0–8 and 432 weights")
    g, config, cap = geometry(k), schedule(k), int(CAPS[k])
    if not refine:
        config[16] = 0
    if not recheck:
        config[13:16] = -1.0, -1.0, 0.0
    y = np.empty(w.shape[:-1])
    counts = np.zeros((*y.shape, len(COUNTERS)), np.int32)
    out = np.full((*y.shape, 2 * len(g), 2), -1.0, np.float32) if rays else None
    engine()(
        np.ascontiguousarray(w, dtype=float),
        y.size,
        g,
        len(g),
        config,
        cap,
        int(trace),
        counts,
        y,
        out.ctypes.data if rays else None,
    )
    if not ((y >= 0) & (y <= 1) & (counts[..., 0] > 0) & (counts[..., 0] <= cap)).all():
        raise ArithmeticError("invalid estimate or charge")
    return y, counts, out


def estimate(w, budget):
    """Price the largest tested schedule that fits, including geometry on cache hits."""
    if not np.isfinite(budget) or budget < CAPS[0]:
        raise ValueError("minimum budget 900000")
    k = int(np.searchsorted(CAPS, budget, side="right")) - 1
    weights = w if isinstance(w, np.ndarray) and w.shape == (432,) else flow.weights(w)
    y, counts, _ = eval_set(weights, k)
    return float(y), int(counts[0])
