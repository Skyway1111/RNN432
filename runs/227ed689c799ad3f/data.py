"""Independent streams, baselines, and native reference counts."""

import ctypes as c
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = HERE / "tmp"
NAMES = ("example", "s0", "s1", "s2", "s3", "s4")
SIGMAS = np.array([0.002, 0.004])
CAPS = np.array([900_000 << j for j in range(4)])
P, I, U = c.c_void_p, c.c_int, c.c_uint64
RAW = ROOT / "data/models.npz"


def digest(a):
    return sha256(a.tobytes() if isinstance(a, np.ndarray) else Path(a).read_bytes()).hexdigest()


def bases():
    with np.load(RAW) as z:
        return np.array(
            [
                np.concatenate([z[f"{name}.{p}"].ravel() for p in ("Wi", "Wh", "Wo")])
                for name in NAMES
            ],
            dtype=np.float64,
        )


def as_tuple(w):
    return w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)


def models(n, seed=2280000):
    a = bases()
    g = np.array([np.random.default_rng(seed + b).standard_normal((n, 432)) for b in range(6)])
    return a[:, None, None, :] + SIGMAS[None, :, None, None] * g[:, None, :, :]


def native(path, name, args, result=None):
    dll = c.CDLL(str(path))
    f = getattr(dll, name)
    f.argtypes = args
    f.restype = result
    return f


LIB = TMP / "gap/.cache"
iid = native(LIB / "iid.so", "iid", (P, I, I, P, U, I, I, P, P))
timer = native(LIB / "timer.so", "t_iid", (P, P, I, I, P, U, I, I, P), U)


def draws(ws, n, seed, bits=64, x=None, trace=None):
    assert ws.dtype == np.float64 and ws.flags.c_contiguous and ws.shape[-1] == 432
    assert bits in (32, 64) and n % (512 // bits) == 0
    generated = x is None
    if not generated:
        assert (
            x.dtype.itemsize * 8 == bits
            and x.flags.c_contiguous
            and x.size == ws.size // 432 * 10 * n
        )
    if trace is not None:
        assert not generated and trace.shape == (ws.size // 432, n, 2) and trace.dtype == np.int32
    out = np.empty(ws.shape[:-1], np.int32)
    iid(
        ws.ctypes.data,
        out.size,
        n,
        None if generated else x.ctypes.data,
        seed,
        bits,
        generated,
        None if trace is None else trace.ctypes.data,
        out.ctypes.data,
    )
    return out


def setup_rank():
    import sweep

    from az.native import F64, I32, INT

    engine = native(
        TMP / "rank/libsweep.so", "sweep", (INT, c.c_double, F64, F64, F64, F64, I32, c.c_long, F64)
    )
    sweep.native = lambda: engine


def controls(ws, cap):
    import flow
    import refine

    setup_rank()
    a, cost, _ = flow.eval_set(ws, *flow.geometry(flow.multiplicity(int(cap))), int(cap))
    rk = np.array([refine.estimate(as_tuple(w), int(cap)) for w in ws.reshape(-1, 432)]).reshape(
        *a.shape, 2
    )
    return np.stack([a, rk[..., 0]], -1), np.stack([cost[..., 0], rk[..., 1]], -1).astype(np.int32)
