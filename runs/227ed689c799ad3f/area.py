"""Conditional winner areas at a fixed arithmetic cap. Inputs are learned weights only."""

import ctypes as ct
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

if __package__:
    from . import grid
else:
    import grid

HERE = Path(__file__).resolve().parent
TMP = HERE / "tmp"
LEVEL = 900_000
SETUP = 2_048
GEOM = 720
NSTAT = 14
FIELDS = (
    "forecast",
    "spent",
    "done",
    "area",
    "partial",
    "prefix",
    "suffix",
    "clip",
    "mass",
    "active",
    "roots",
    "pieces",
    "polygons",
    "dense_extra",
)
P, I, U = ct.c_void_p, ct.c_int, ct.c_uint64


@cache
def native(name="sheet"):
    path = TMP / (name + ".so")
    if not path.exists():
        subprocess.run(["make", "-s", "tmp/" + name + ".so"], cwd=HERE, check=True)
    f = ct.CDLL(str(path)).solve
    f.argtypes = [P, I, P, I, I, I, P, P]
    f.restype = U
    return f


def block(index, seed, raw=False, **kwargs):
    tab, wt, size = grid.grid(index, seed, **kwargs)
    # Process coupled panels first. An interrupted prefix renormalizes by its true-label mass.
    order = np.argsort(-(tab[:, 15] > 0).astype(int), kind="stable")
    denom = (tab[:, -3:] * size).sum(-1)
    cells = np.column_stack((tab, denom))[order]
    return (cells, wt[order]) if raw else cells


def solve(ws, tab, cap, mode=0, detailed=False, name="sheet"):
    ws = np.ascontiguousarray(ws, np.float64)
    assert ws.shape[-1] == 432 and tab.shape[1] == 22
    assert tab.flags.c_contiguous and tab.dtype == np.float64
    assert SETUP + len(tab) * GEOM <= cap < 2**31
    out = np.empty((*ws.shape[:-1], NSTAT))
    raw = np.full((*ws.shape[:-1], len(tab), 4), np.nan) if detailed else None
    elapsed = native(name)(
        ws.ctypes.data,
        ws.size // 432,
        tab.ctypes.data,
        len(tab),
        mode,
        int(cap),
        out.ctypes.data,
        raw.ctypes.data if detailed else None,
    )
    if not (
        np.isfinite(out).all()
        and (out[..., 1] <= cap).all()
        and (out[..., 1] == SETUP + len(tab) * GEOM + out[..., 5:9].sum(-1)).all()
    ):
        raise ArithmeticError("invalid estimate or work")
    return out, raw, elapsed


SEED = 2283000
INDEX = (106, 6, 1, 53)


def assignments(n, index=INDEX):
    return tuple(SEED + 256 * h + index[h.bit_length()] for h in range(n))


@cache
def geometry(n, index=INDEX):
    if n > 8:
        return block(
            range(n),
            2286400 + n.bit_length(),
            bins=4 + int(np.sqrt(n / 2)),
            priority=[0, 2, 0, 1, 2, 0, 1],
        )
    return np.vstack([block([h], s) for h, s in enumerate(assignments(n, index))])


def estimate(w, budget):
    """Return runner-up probability and charged arithmetic for a supported cap."""
    if len(w) != 3 or [np.shape(a) for a in w] != [(16,), (16, 16), (10, 16)]:
        raise ValueError("expected 432 weights in (Wi,Wh,Wo) order")
    n = int(budget) // LEVEL
    if n not in (1, 2, 4, 8, 16, 64, 256) or n * LEVEL != budget:
        raise ValueError("expected 900000 times 1, 2, 4, 8, 16, 64 or 256")
    flat = np.concatenate([np.ravel(v) for v in w], dtype=np.float64)
    z, _, _ = solve(flat, geometry(n), int(budget))
    return float(z[0]), int(z[1])
