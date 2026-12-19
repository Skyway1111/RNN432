"""Integrate the runner-up's winning intervals over the last arrival among the top three inputs."""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from az.estimators import flow
from az.native import F32, F64, I32, INT, kernel

SEEDS = (2401139, 2401564, 2402155, 2402935, 2403095, 2403605, 2404084, 2404600, 2405134)
CAPS = 900_000 << np.arange(len(SEEDS))


@cache
def geometry(k):
    """Preselected rank positions, values and three possible runner-up intervals."""
    if not 0 <= k < len(SEEDS):
        raise ValueError("expected budget level 0–8")
    build = kernel(Path(__file__).with_name("rivals_grid.cpp"), "layout", (INT, ct.c_uint64, F32), *flow.FLAGS)
    grid = np.empty((110 << k, 21), np.float32)
    seed = np.random.PCG64([SEEDS[k], k]).random_raw()
    build(1 << k, seed, grid)
    grid.flags.writeable = False
    return grid


@cache
def engine():
    return kernel(__file__, "sweep", (F64, F32, INT, INT, I32), *flow.FLAGS, result=ct.c_double)


def estimate(w, budget):
    """Return the estimated accuracy and scalar work, charging for the grid even on cache hits."""
    if not np.isfinite(budget) or budget < CAPS[0]:
        raise ValueError("minimum budget 900000")
    w = flow.weights(w)
    if not np.isfinite(w).all():
        raise ValueError("expected finite weights")
    k = int(np.searchsorted(CAPS, budget, side="right")) - 1
    grid = geometry(k)
    counts = np.empty(2, np.int32)
    y = engine()(w, grid, len(grid), int(CAPS[k]), counts)
    work, done = map(int, counts)
    if not (0 <= y <= 1 and 0 < work <= CAPS[k] and 0 < done <= len(grid)):
        raise ArithmeticError("invalid sweep estimate, row count or charge")
    return y, work
