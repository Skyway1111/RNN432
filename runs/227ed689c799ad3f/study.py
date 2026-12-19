"""Frozen panels, simulator controls and counterfactuals."""

import os
from functools import cache
from pathlib import Path

import area
import grid
import numpy as np
from scipy.special import ndtr, ndtri

import data

OUT = Path(os.environ.get("RUN_OUT", data.HERE))
DEV = os.environ.get("AREA_DEV") == "1"
N = 4 if DEV else 1024
NH = 2 if DEV else 128
NC = 2 if DEV else 128
NL = 2 if DEV else 64
NT = 2 if DEV else 96
NT_HIGH = 1 if DEV else 6
STRATA = 4 if DEV else 32
REPS = 1 if DEV else 4
REF = 2**15 if DEV else 2**20
BOOT = 1000 if DEV else 20000
LEVELS = (1, 2, 4, 8)
HIGH = (16, 64, 256)
CASES = (
    "area",
    "center",
    "fixed",
    "stationary",
    "two_slices",
    "stagger",
    "whole",
    "whole_center",
    "gap",
    "rank",
    "lattice",
    "raw",
    "wide",
    "direct",
    "neutral",
    "omit",
)
HIGH_CASES = ("area", "center", "gap", "rank", "lattice")
OFFSET = 2280000 if DEV else 2290000
ROOT = OFFSET + 600 if DEV else OFFSET
POINT = data.native(
    data.TMP / "points.so",
    "points",
    (data.P, data.I, data.P, data.I, data.P, data.I, data.P, data.P),
)


def weights(b):
    w = data.bases()[b]
    g = np.random.default_rng(ROOT + b).standard_normal((N, 432))
    return w + data.SIGMAS[:, None, None] * g


def read(key):
    return np.load(OUT / (key + ".npz"))


def save(key, **items):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (key + ".npz"), **items)
    print(key, [(k, v.shape, data.digest(v)[:16]) for k, v in items.items()], flush=True)


def coords(tab):
    i, j, k = tab[:, 10:13].astype(np.int32).T
    h = np.arange(len(tab))
    a, b = tab[h, i], tab[h, j]
    u = ndtr(tab[h, k])
    x, y = (ndtr(a) - u) / tab[:, 16], (ndtr(b) - u) / tab[:, 16]
    d = x - y
    z = y / (1 - d)
    return u, d, z, tab[:, 15] * (1 - d)


@cache
def whole(n):
    # Pay for a strip at all earlier separations. Shuffle to limit ordering bias at exhaustion.
    rng = np.random.default_rng(2286601)
    chunks = []
    for h, seed in enumerate(area.assignments(n)):
        tab = area.block([h], seed, near=grid.WIDTH, bins=22)
        chunks.append(tab[rng.permutation(len(tab))])
    return np.vstack(chunks)


@cache
def raw(n):
    pieces = []
    for h, seed in enumerate(area.assignments(n)):
        tab, wt = area.block([h], seed, raw=True)
        tab[:, 18:] = wt[:, None]
        pieces.append(tab)
    return np.vstack(pieces)


@cache
def probes(n):
    tab = area.geometry(n)
    u, d, z, _ = coords(tab)
    v = z * (1 - d)
    length = np.c_[v, d, 1 - d - v]
    x = np.c_[np.zeros(len(v)), v, v + d]
    count = np.where(tab[:, 12] < 8, 2, 5)
    shift = np.random.default_rng(2286622).random((len(tab), 3, 5))
    r = ((shift + np.arange(5)) / count[:, None, None]) % 1.0
    val = x[:, :, None] + r * length[:, :, None]
    normal = ndtri(u[:, None, None] + tab[:, 16, None, None] * val)
    return np.column_stack((length, normal.reshape(-1, 15)))


def points(ws, n, detail=False):
    tab = area.geometry(n)
    x = probes(n)
    assert ws.flags.c_contiguous and ws.dtype == np.float64
    z = np.empty((*ws.shape[:-1], 3))
    h = np.full((*ws.shape[:-1], len(x), 3), np.nan) if detail else None
    POINT(
        ws.ctypes.data,
        ws.size // 432,
        tab.ctypes.data,
        len(tab),
        x.ctypes.data,
        n * area.LEVEL,
        z.ctypes.data,
        None if h is None else h.ctypes.data,
    )
    assert np.isfinite(z).all() and (z[..., 1] <= n * area.LEVEL).all()
    return z, h


@cache
def qmc_points(n):
    from az.estimators import lattice

    m = area.LEVEL * n // 3000
    X, truth = (
        lattice.inputs(*lattice.strata(area.LEVEL * n, 3000))
        if m >= 720
        else lattice.latin_inputs(int(m // 90))
    )
    x = X.numpy()
    assert np.array_equal(np.argsort(x)[:, -2], truth.numpy())
    extra = (-len(x)) % 8
    arr = np.vstack([x, x[:extra]]).T.copy()
    assert 3000 * len(arr.T) <= area.LEVEL * n
    return arr, len(x)


def lattice(ws, n):
    x, k = qmc_points(n)
    trace = np.empty((1, x.shape[1], 2), np.int32)
    values = []
    for w in ws.reshape(-1, 432):
        hits = int(data.draws(w, x.shape[1], 0, x=x, trace=trace))
        hits -= np.count_nonzero(trace[0, k:, 0] == trace[0, k:, 1])
        values.append(hits / k)
    return np.array(values).reshape(ws.shape[:-1]), x.shape[1] * 3000
