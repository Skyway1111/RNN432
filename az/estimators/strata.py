"""Integrate the last of the top three inputs by sharing prefixes across weighted points."""

import ctypes as ct
from functools import cache

import numpy as np

from az.estimators import flow
from az.model import DATA
from az.native import F32, F64, INT, kernel

CAPS = (900_000, 1_800_000, 3_600_000, 7_200_000)


@cache
def layout(budget, rule):
    """Each block stores fork time, point count, prefix, then suffixes with labels and masses."""
    if budget not in CAPS or rule not in ("switch", "mass", "uniform"):
        raise ValueError("expected one of the four budgets and a switch, mass or uniform grid")
    n = int(budget) // CAPS[0]
    with np.load(DATA / "strata.npz") as z:
        grid = np.ascontiguousarray(z[rule + str(n)], dtype=np.float32)
    rows = 146 * n
    blocks = (rows + 15) // 16
    work = 2048 + 720 * rows
    offset = 0
    for _ in range(blocks):
        p, count = map(int, grid[offset : offset + 2])
        if not (2 <= p <= 9 and 3 <= count <= 14):
            raise ValueError("invalid prefix or point count")
        offset += 2 + 16 * (p + (12 - p) * count)
        work += 16 * (304 + 288 * (p - 2) + count * (240 + 288 * (9 - p)))
    if offset != len(grid) or work > budget or not np.isfinite(grid).all():
        raise ValueError("invalid grid or charge")
    grid.flags.writeable = False
    return grid, blocks, work


@cache
def engine():
    return kernel(__file__, "strata", (F64, F32, INT), *flow.FLAGS, result=ct.c_double)


def estimate(w, budget, *, rule="switch"):
    """Estimate accuracy and return the scalar charge, including setup and padded lanes."""
    grid, blocks, work = layout(budget, rule)
    w = flow.weights(w)
    if not np.isfinite(w).all():
        raise ValueError("expected finite weights")
    return engine()(w, grid, blocks), work
