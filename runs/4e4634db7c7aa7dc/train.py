"""Matched training, with optional moment forks after update 1536."""
import ctypes
import subprocess
import tempfile
from functools import cache

import numpy as np

from az import tiny
from predict import CUT, HERE

ARMS = 'U D P J+ J- M N L Us Ds Uz Dz'.split()
TIMES = np.array([*range(0, 2049, 64), 2560, 3072, 4096, 8192, tiny.WARMUP])
OFFSET = 3100000
ALT = 4100000


@cache
def kernel(source='intervene'):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        lib = f'{tmp}/branch.so'
        subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-fopenmp-simd',
                        '-fPIC', '-shared', HERE/(source+'.cpp'), '-o', lib], check=True)
        so = ctypes.CDLL(lib)
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    for fn, n, m in [(so.train, 3, 3), (so.branch, 3, 4), (so.gradient, 0, 3), (so.split, 0, 3)]:
        fn.argtypes = [ctypes.c_int]*n + [arr]*m
        fn.restype = None
    if source == 'restart':
        so.fresh.argtypes = [ctypes.c_int]*2 + [arr]*2
        so.fresh.restype = None
    if source == 'local':
        so.local.argtypes = so.branch.argtypes
        so.local.restype = None
    return so


def run(start, data_seed, arms=8, times=TIMES, target=None):
    assert arms in (2, 8, 12) and times[0] == 0
    if target is not None:
        assert target in (0, 1)
        arms = 4
    rng = np.random.default_rng(data_seed)
    st = np.zeros((arms, 3, 10))
    st[:, 0] = start
    aux = np.zeros((arms, 18))
    path = np.empty((len(times), arms, 10))
    path[0] = start
    fork = np.zeros((2, 3, 10))
    k = kernel('local') if target is not None else kernel()
    buf = np.empty((512, arms, 10))
    for t in range(0, times[-1], 512):
        n = min(times[-1]-t, 512)
        b = rng.standard_normal((n, 2, 1024))
        if t == CUT:
            fork[:] = st[:2]
            if arms == 12:
                st[8:12, 0] = np.tile(st[:2, 0], (2, 1))
                st[8:10, 1:] = st[1::-1, 1:]
                st[10:, 1:] = 0
        active = min(8, arms) if t < CUT else arms
        if target is not None and t < CUT:
            k.local(t, n, int(target), b, st, aux, buf)
        elif t < CUT or (arms >= 8 and t < 2*CUT):
            k.branch(t, n, active, b, st, aux, buf)
        else:
            k.train(t, n, active, b, st, buf)
        lo, hi = np.searchsorted(times, [t, t+n], side='right')
        if hi > lo:
            batch = buf.ravel()[:n*active*10].reshape(n, active, 10)
            path[lo:hi, :active] = batch[times[lo:hi]-t-1]
            if active < arms:
                path[lo:hi, 8:] = np.tile(path[lo:hi, :2], (1, 2, 1))
    if not (np.isfinite(path).all() and np.isfinite(aux).all()):
        raise FloatingPointError('non-finite training state')
    if target is not None:
        assert aux.max() < 1e-12
        return path
    return path, fork, aux[:8, 4:14].copy()


def restore(fork, seed, steps=tiny.WARMUP):
    """Zero m, zero m and Wi v, and reset all moments with fresh bias clock."""
    rng = np.random.default_rng(seed)
    k = kernel('restart')
    st = np.tile(fork, (3, 1, 1))
    st[:, 1] = 0
    st[2:4, 2, :2] = 0
    st[4:, 2] = 0
    buf = np.empty((512, 4, 10))
    for t in range(0, steps, 512):
        n = min(steps-t, 512)
        batch = rng.standard_normal((n, 2, 1024))
        if t >= CUT:
            k.train(t, n, 4, batch, st, buf)
            k.fresh(t, n, batch, st[4:])
    assert np.isfinite(st).all()
    return st[:, 0]
