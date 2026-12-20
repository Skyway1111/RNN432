"""One native hybrid query on the exact integrated schedule, including its active-price cut."""
import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
from az.estimators import hybrid as h

DIR = Path(__file__).resolve().parent
CACHE = DIR / ".cache"
CAPS = 2160000 * 4**np.arange(4)
P, I, L = ct.c_void_p, ct.c_int, ct.c_long


def fn(lib, name, *args):
    f = getattr(ct.CDLL(str(CACHE / (lib + ".so"))), name)
    f.argtypes = args
    f.restype = L
    return f


@cache
def native():
    return fn("fast", "query", P, P, P, P, P, P, I)


def all_points(cap, seed):
    counts = h.schedule(cap, h.POINT_COST)
    if cap == CAPS[0]:
        counts[-2:] = 2
    grid = h.lines(counts, np.random.default_rng([seed, int(cap), 4]))
    return h.point_query(grid, cap, np.random.default_rng([seed, int(cap), 5]))


@cache
def pack_fn():
    return fn("fast", "pack", P, I, I, I, P, P, P, P, P, P)


def pack(q):
    """Group by k, retaining original row keys for the active-price cut."""
    x, idx, _, weight, tilt = q.grid
    n = len(x)
    trials = 0 if q.trial is None else len(q.trial)
    assert idx.shape == (n,3) and x.shape == (n,10) and n < 2**24
    assert weight.shape == tilt.shape == (n,)
    assert (q.spec is None) == (q.trial is None)
    if q.spec is not None:
        assert q.spec.shape == (n,2) and q.trial.shape == (q.spec[:,0].sum(),3)
    arrays = x, idx, weight, tilt, q.spec, q.trial
    for a, t in zip(arrays, (float,np.int32,float,float,np.int32,float)):
        assert a is None or (a.dtype == t and a.flags.c_contiguous)
    buf = np.zeros(4+4*n+14*(n+120)+3*(trials+120*9),'f')
    used = pack_fn()(buf.ctypes.data, n, q.cap, q.setup,
                     *(a.ctypes.data if a is not None else None for a in arrays))
    if not 0 < used <= len(buf):
        raise ValueError("expected a frozen hybrid layout")
    return buf[:used]


def run(w, points, lines=None, *, audit=False, stage=0):
    assert w.dtype == float and w.shape == (432,) and w.flags.c_contiguous
    args = (points, lines)
    raw = tuple(np.empty((g.view('i')[0],9)) if audit and g is not None else None for g in args)
    z = np.zeros((2,4))
    ptr = lambda a: a.ctypes.data if a is not None else None
    ns = native()(ptr(w), ptr(points), ptr(lines), ptr(z), ptr(raw[0]), ptr(raw[1]), stage)
    if ns < 0:
        raise ArithmeticError("native knot buffer exhausted or no completed row")
    return ns, z, raw


def estimate(w, cap, seed):
    _, z, _ = run(w, *map(pack, h.layout(cap, seed)))
    return h.combine(*z)
