"""Independent Gaussian inputs, two disjoint half-panels. Build with make first."""

import ctypes as ct
from functools import cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ("example", "s0", "s1", "s2", "s3", "s4")
SIGMAS = (0.002, 0.004)
DATA = ROOT.parents[1] / "data" / "models.npz"
_CLASSIFY = ct.CDLL(str(ROOT / ".cache/ref.so")).classify
_CLASSIFY.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
_CLASSIFY.restype = ct.c_int


N = 640
REF = 2**20
CLEAN_REF = 2**22


@cache
def base(b):
    with np.load(DATA) as f:
        return tuple(f[f"{NAMES[b]}.{k}"] for k in ("Wi", "Wh", "Wo"))


@cache
def noise(b, dev):
    rng = np.random.default_rng((2070000 if dev else 2060000) + b)
    return rng.standard_normal((N, 432))


def weights(b, j, s, dev=False):
    z = noise(b, dev)[j]
    return tuple(a + SIGMAS[s] * d.reshape(a.shape) for a, d in zip(base(b), np.split(z, [16, 272])))


def classify(w, x, labels=False):
    assert all(a.flags.c_contiguous and a.dtype == np.float64 for a in [*w, x])
    d, n = x.shape
    assert d == 10 and n % 8 == 0
    out = np.empty(n, dtype=np.int32) if labels else None
    hits = _CLASSIFY(x.ctypes.data, n, *(a.ctypes.data for a in w), out.ctypes.data if labels else None)
    return (hits, out) if labels else hits


def panel(w, seed, n):
    rng = np.random.default_rng(seed)
    chunk = min(n // 2, 4096)
    assert n % (2 * chunk) == 0
    return [
        sum(classify(w, rng.standard_normal((10, chunk))) for _ in range(n // (2 * chunk)))
        for half in range(2)
    ]


def smoke():
    tic = process_time()
    for b in range(6):
        w = weights(b, 0, 0, dev=True)
        x = np.random.default_rng([2070101, b]).standard_normal((10, 8192))
        hits, out = classify(w, x, True)
        h = np.zeros((len(out), 16))
        for v in x:
            h = np.maximum(0, h @ w[1].T + v[:, None] * w[0])
        np.testing.assert_array_equal(out, (h @ w[2].T).argmax(1))
        assert hits == sum(out == x.argsort(0)[-2])
    print("independent NumPy check", 6 * len(out), process_time() - tic)
    tic, wall = process_time(), perf_counter()
    for b in range(6):
        w = weights(b, 0, 1, dev=True)
        n = 2**19
        print(b, panel(w, [2070100, b, 0, 1], n), flush=True)
    print(
        "cpu wall microsec per row",
        process_time() - tic,
        perf_counter() - wall,
        1e6 * (process_time() - tic) / (n * 6),
    )


if __name__ == "__main__":
    smoke()
