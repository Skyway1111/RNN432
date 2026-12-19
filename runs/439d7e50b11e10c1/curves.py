"""Gaussian last-token decision curves from raw ARC arrays."""

import ctypes
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parent
NAMES = ("example", "s0", "s1", "s2", "s3", "s4")


def compile_kernel():
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / "envelope.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-fPIC",
                "-shared",
                ROOT / "envelope.cpp",
                ROOT / "compact.cpp",
                "-o",
                path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    n = ctypes.c_int
    lib.envelope.argtypes = [n, n, f, f, f, f, f, i]
    lib.distance.argtypes = [n, n, n, f, i, f, i, f]
    lib.partitions.argtypes = [n, n, n, f, i, f]
    lib.coverage.argtypes = [n, n, f, i, f]
    lib.coverage.restype = None
    lib.fit_steps.argtypes = [n, n, n, n, f, i, i, f, f, i]
    lib.fit_steps.restype = None
    lib.distance.restype = lib.partitions.restype = None
    return lib


KERNEL = compile_kernel()


class Curve(NamedTuple):
    p: np.ndarray  # upper CDF endpoint
    y: np.ndarray  # winning class up to this endpoint
    z: np.ndarray | None = None

    def distance(self, other):
        n, k = self.p.shape
        assert len(other.p) == n
        out = np.empty(n)
        KERNEL.distance(n, k, other.p.shape[1], self.p, self.y, other.p, other.y, out)
        return out

    def partitions(self, test=True):
        n, k = self.p.shape
        size = 16 if test else 8
        assert n % size == 0
        out = np.empty((n // size, 6))
        KERNEL.partitions(len(out), k, size, self.p, self.y, out)
        return out if test else out[:, :2]


class Model(NamedTuple):
    wi: np.ndarray
    wh: np.ndarray
    wo: np.ndarray

    def offset(self, x, freeze=None, jac=False):
        """Offset of all last-step gates. Optional original gates or input derivative."""
        n = len(x)
        h = np.zeros((n, 16))
        if jac:
            J = np.zeros((n, 16, 9))
        if freeze is not None:
            old = h
        for i, v in enumerate(x.T):
            pre = h @ self.wh.T + v[:, None] * self.wi
            if freeze is None:
                h = np.maximum(pre, 0)
            else:
                old = np.maximum(old @ self.wh.T + freeze[:, i, None] * self.wi, 0)
                h = pre * (old > 0)
            if jac:
                J = self.wh @ J
                J[:, :, i] += self.wi
                J *= (pre > 0)[:, :, None]
        return (h @ self.wh.T, self.wh @ J) if jac else h @ self.wh.T

    def curves(self, b, owner=None, roots=False):
        n = len(b)
        if owner is None:
            owner = b
        assert b.shape == owner.shape == (n, 16)
        cap = 16
        while True:
            ends = np.empty((n, cap))
            y = np.empty((n, cap), np.int32)
            k = KERNEL.envelope(n, cap, self.wi, self.wo.T.copy(), owner, b, ends, y)
            if k >= 1:
                break
            cap *= 2
            assert cap <= 256
        z = ends[:, :k].copy()
        assert np.all(z[:, 1:] >= z[:, :-1]) and np.isposinf(z[:, -1]).all()
        return Curve(ndtr(z), y[:, :k].copy(), z if roots else None)

    def responses(self, x):
        return self.curves(self.offset(x))


def load(name, step=None):
    key = name if step is None else f"{name}.{step}"
    path = "models" if step is None else "checkpoints"
    with np.load(f"data/{path}.npz") as data:
        return Model(*(data[f"{key}.{k}"].copy(order="C") for k in ("Wi", "Wh", "Wo")))


def task(x):
    idx = np.argsort(x, axis=1)[:, -2:]
    p = ndtr(np.take_along_axis(x, idx, axis=1))
    return Curve(
        np.column_stack([p, np.ones(len(x))]),
        np.column_stack([idx[:, 0], np.full(len(x), 9), idx[:, 1]]).astype(np.int32),
    )


def redraw(x, u, t, k, ordered=False):
    """Conditionally independent magnitudes. Optional conditioning on full prefix permutation."""
    a = x[:, :t]
    idx = a.argsort(axis=1)
    bound = np.take_along_axis(a, idx[:, [-k]], axis=1)
    vals = ndtri(ndtr(bound) * u)
    y = x.copy()
    low = idx[:, : t - k].copy()
    if ordered:
        vals.sort(axis=1)
    else:
        low.sort(axis=1)
    np.put_along_axis(y, low, vals, axis=1)
    order = y[:, :t].argsort(axis=1)
    assert (order[:, -k:] == idx[:, -k:]).all()
    if ordered:
        assert (order == idx).all()
    return y
