"""Perturbations and independent Gaussian panels. No estimator imports."""

import ctypes as ct
import os
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = Path(os.getenv("RUN_OUT", ROOT / ".cache/replay"))
NAMES = ("example", "s0", "s1", "s2", "s3", "s4")
SCALE = (0.002, 0.004)
CAPS = np.array([900000, 1800000, 3600000, 7200000])
DEV, HOLD = 2190000, 2180000
ptr, I = ct.c_void_p, ct.c_int


@cache
def bases():
    with np.load(ROOT.parents[1] / "data/models.npz") as z:
        return np.array([np.concatenate([z[f"{b}.{k}"].ravel() for k in ("Wi", "Wh", "Wo")]) for b in NAMES])


def models(b, n, seed):
    noise = np.random.default_rng(seed + b).standard_normal((n, 432))
    return bases()[b] + np.array(SCALE)[:, None, None] * noise


def unpack(w):
    return w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)


def direct(w, x):
    a, r, o = unpack(w)
    h = np.zeros((x.shape[1], 16))
    for v in x:
        h = np.maximum(0.0, h @ r.T + v[:, None] * a)
    return h @ o.T


@cache
def backend():
    fn = ct.CDLL(str(ROOT / ".cache/iid.so")).iid
    fn.argtypes = [ptr, I, I, ptr, ct.c_uint64, I, I, ptr, ptr]
    fn.restype = None
    return fn


def sample(w, n, seed=None, x=None, trace=False, bits=64):
    assert w.dtype == np.float64 and w.flags.c_contiguous and w.shape[-1] == 432
    size = w.size // 432
    assert bits in [32, 64] and n % (512 // bits) == 0
    dtype = np.float64 if bits == 64 else np.float32
    if trace and x is None:
        x = np.empty((*w.shape[:-1], 10, n), dtype)
    if x is not None:
        assert x.dtype == dtype and x.flags.c_contiguous and x.shape == (*w.shape[:-1], 10, n)
    assert x is not None or seed is not None
    counts = np.empty(w.shape[:-1], np.int32)
    d = np.empty((*w.shape[:-1], n, 2), np.int32) if trace else None
    backend()(
        w.ctypes.data,
        size,
        n,
        None if x is None else x.ctypes.data,
        seed or 0,
        bits,
        seed is not None,
        None if d is None else d.ctypes.data,
        counts.ctypes.data,
    )
    return (counts, d, x) if trace else counts


def panel(w, n, seed):
    rng = np.random.default_rng(seed)
    chunk = min(8192, n // 2)
    assert n % (2 * chunk) == 0
    return [
        sum(int(sample(w, chunk, x=rng.standard_normal((10, chunk)))) for _ in range(n // (2 * chunk)))
        for _ in range(2)
    ]


# The smoke run has a separate seed root and never writes to the evidence directory.
SMOKE = os.getenv("DEV_ONLY") == "1"
ROOTSEED = DEV if SMOKE else HOLD
N = 3 if SMOKE else 1024
NC = 2 if SMOKE else 160
NH = 2 if SMOKE else 160
NALT = 2 if SMOKE else 64
NLAYOUT = 12
REF = 2**14 if SMOKE else 2**20
CLEAN_REF = 2**14 if SMOKE else 2**22
HI = np.array([14_400_000, 28_800_000, 57_600_000, 115_200_000, 230_400_000])
STRATA = 8 if SMOKE else 64


def digest(a):
    import hashlib

    return np.frombuffer(hashlib.sha256(np.ascontiguousarray(a).tobytes()).digest(), np.uint8)


def cohort(n=N):
    return np.stack([models(b, n, ROOTSEED) for b in range(6)])


NH_DIAG = 1 if SMOKE else 16
HIGH_STRATA = 4 if SMOKE else 16
SPARSE_REPS = 1 if SMOKE else 4
