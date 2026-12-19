"""Estimate M16,10 runner-up accuracy from (Wi, Wh, Wo) and a scalar work cap."""

import ctypes as ct
from functools import cache
from pathlib import Path
from platform import machine

import numpy as np

from az.native import kernel

FLAGS = ("-march=native", "-ffp-contract=fast", "-fno-math-errno")
if machine() == "x86_64":
    FLAGS += ("-mprefer-vector-width=512",)
ptr, I = ct.c_void_p, ct.c_int
STRAIGHT, EXP, LAST, NEXT, FIXED, SKIP_WATCH, _, END, STREAM = (1 << j for j in range(9))
STANDARD = ((0.06, 0.22, 0.70), (0.03, 0.16, 0.70))
PRIMARY = STREAM | LAST | NEXT
SEED = 2192212
COUNTERS = ("ops", "tie_wins", "watch", "lower", "upper", "k1", "k2", "k3", "dense_steps", "follow")


@cache
def engine():
    return kernel(__file__, "solve", (ptr, I, ptr, ptr, I, I, I, ptr, ptr, ptr), *FLAGS)


@cache
def placement(symbol, args):
    return kernel(Path(__file__).with_name("placement.cpp"), symbol, args, *FLAGS)


@cache
def rules(kt=STANDARD, watch=0.02):
    return np.array([np.r_[0.0, g, np.exp(-3 * np.r_[0.0, g]), watch] for g in kt], np.float32)


def layout(m, seed=SEED, kt=STANDARD, watch=0.02, pro=1, details=False):
    if m not in (2, 4) and not (0 < m <= 512 and m % 8 == 0):
        raise ValueError("expected 2, 4 or a multiple of eight up to 512")
    r = rules(kt, watch)
    n = m * 45
    f = np.empty((n, 24), np.float32)
    u = np.empty((n, 9)) if details else None
    pos = np.empty((n, 10), np.int32) if details else None
    placement("place", (I, ct.c_uint, ptr, ptr, I, ptr, ptr))(
        m,
        seed,
        r.ctypes.data,
        f.ctypes.data,
        pro,
        u.ctypes.data if details else None,
        pos.ctypes.data if details else None,
    )
    return (f, r, u, pos) if details else (f, r)


def eval_set(w, f, r, cap, mode=PRIMARY, rays=False):
    if w.shape[-1] != 432 or w.dtype != np.float64 or not w.flags.c_contiguous:
        raise ValueError("expected rows of 432 contiguous float64 weights")
    assert f.shape == (len(f), 24) and r.shape == (2, 9)
    assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in (f, r))
    y = np.empty(w.shape[:-1])
    c = np.zeros((*y.shape, len(COUNTERS)), np.int32)
    p = np.empty((*y.shape, 2 * len(f)), np.float32) if rays else None
    engine()(
        w.ctypes.data,
        y.size,
        f.ctypes.data,
        r.ctypes.data,
        len(f),
        int(cap),
        mode,
        c.ctypes.data,
        y.ctypes.data,
        p.ctypes.data if rays else None,
    )
    if not ((y >= -1e-6) & (y <= 1.000001) & (c[..., 0] > 0) & (c[..., 0] <= cap)).all():
        raise ArithmeticError("nonfinite estimate or budget exceeded")
    return y, c, p


def multiplicity(budget):
    if not 900_000 <= budget <= 230_400_000:
        raise ValueError("expected 900K to 230.4M operations")
    if budget < 2_700_000:
        return 2 if budget < 1_350_000 else 4
    return 8 * ((budget + 1_800_000) // 3_600_000)


@cache
def geometry(m):
    return layout(m)


def weights(w):
    if isinstance(w, np.ndarray) and w.shape == (432,):
        return np.ascontiguousarray(w, dtype=np.float64)
    if len(w) != 3 or [np.shape(a) for a in w] != [(16,), (16, 16), (10, 16)]:
        raise ValueError("expected the 432 weights of M16,10")
    return np.concatenate([np.ravel(a) for a in w], dtype=np.float64)


def estimate(w, budget):
    """Return probability and charged scalar work. Host arrays in az.model order."""
    B = int(budget)
    y, c, _ = eval_set(weights(w), *geometry(multiplicity(B)), B)
    return float(y), int(c[0])
