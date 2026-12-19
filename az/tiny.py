"""Two-step ReLU training and an analytic approximation to the population gradient."""
import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from az.model import W
from az.zoo import flat, initialize

WARMUP = 2**14


def initial(seed):
    """Flat Wi, Wh, Wo as initialized by the ARC loop. Initialize before starting threads."""
    return flat(initialize(seed, (2, 2)))


def unpack(w):
    return W(w[:2], w[2:6].reshape(2, 2), w[6:].reshape(2, 2))


@cache
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "tiny.so"
        subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp-simd", "-fPIC", "-shared",
                        Path(__file__).with_suffix(".cpp"), "-o", lib], check=True)
        fn = ctypes.CDLL(str(lib)).train
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fn.argtypes = [ctypes.c_int]*3 + [array]*3 + [np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")]
        fn.restype = None
        return fn


def train(starts, seed, steps=WARMUP, release=None):
    """Run on shared batches, returning (steps + 1, arms, 10) including initialization.

    release[arm, unit] is the number of initial steps to detach the first use of that input weight.
    """
    starts = np.atleast_2d(starts)
    if starts.ndim != 2 or starts.shape[1] != 10:
        raise ValueError("expected ten parameters per model")
    if release is None:
        release = np.zeros((len(starts), 2), dtype=np.int32)
    else:
        release = np.ascontiguousarray(release, dtype=np.int32)
        if release.shape != (len(starts), 2) or (release < 0).any():
            raise ValueError("expected a nonnegative release step per arm and unit")
    state = np.zeros((len(starts), 3, 10))
    state[:, 0] = starts
    path = np.empty((steps+1, len(starts), 10))
    path[0] = starts
    rng = np.random.default_rng(seed)
    run = _kernel()
    for t in range(0, steps, 512):
        batch = rng.standard_normal((min(steps-t, 512), 2, 1024))
        run(t, len(batch), len(starts), batch, state, path[t+1:t+1+len(batch)], release)
    if not np.isfinite(path).all():
        raise FloatingPointError("non-finite training trajectory")
    return path


def _geometry(w):
    a = w[:, :2]
    d = w[:, 8:] - w[:, 6:8]
    R = w[:, 2:6].reshape(-1, 2, 2)
    s = np.array([[-1], [1]])
    prev = np.maximum(a[:, None] * s, 0)
    c = prev @ R.transpose(0, 2, 1)
    return a, d, R, s, prev, c


def _pullback(planes, da, dc, feedback):
    a, d, R, s, prev, c = planes
    gd = (da*a[:, None] + dc*c).sum(1)
    upstream = d[:, None] * dc
    gR = upstream.transpose(0, 2, 1) @ prev
    ga = d * da.sum(1)
    if feedback:
        ga += ((upstream @ R) * (prev > 0) * s).sum(1)
    return np.column_stack([ga, gR.reshape(-1, 4), -gd, gd])


def teacher(w, feedback=True):
    """Exact population gradient of the linear term in binary cross-entropy, batched over models."""
    planes = _geometry(w)
    a, _, _, s, _, c = planes
    r = np.hypot(a[:, None], c)
    h = (c + s*a[:, None] > 0).astype(float)
    f = np.sign(a[:, None]) * (1-2*h) / np.where(r > 0, r, 1)
    da = f * a[:, None] + np.sqrt(2)*h
    dc = np.sign(a[:, None]) + f*c - np.sqrt(2)*s*h
    return _pullback(planes, da, dc, feedback) / (4*np.sqrt(2*np.pi))


@cache
def _quadrature():
    return np.polynomial.legendre.leggauss(4)


def confidence(w, mode="radial", feedback=True):
    """Approximate the gradient of E log cosh(z/2) on each constant-gate sector."""
    planes = _geometry(w)
    a, d, _, _, _, c = planes
    # x = s r cos(t), y = r sin(t). Split each half-plane where c cos(t) + a sin(t) vanishes.
    roots = np.arctan2(-c, abs(a[:, None])) * np.where(a[:, None] < 0, -1, 1)
    lo, hi = np.moveaxis(np.sort(roots, axis=-1), 2, 0)
    half = np.full_like(lo, np.pi/2)
    knots = np.stack([-half, lo, hi, half], 2)
    mid = (knots[:, :, 1:] + knots[:, :, :-1]) / 2
    radius = np.diff(knots, axis=2) / 2
    active = np.sin(mid)[..., None]*a[:, None, None] + np.cos(mid)[..., None]*c[:, :, None] > 0
    coeff = active*d[:, None, None]
    A = (coeff*a[:, None, None]).sum(-1)
    C = (coeff*c[:, :, None]).sum(-1)
    g, weights = _quadrature()
    t = mid[..., None] + radius[..., None]*g
    x, y = np.cos(t), np.sin(t)
    b = A[..., None]*y + C[..., None]*x
    if mode == "radial":
        f = b/np.sqrt(1 + 2/np.pi*b*b)
    elif mode == "sector":
        f = b/np.sqrt(1 + 2/np.pi*(A**2+C**2)[..., None])
    elif mode == "quadratic":
        f = b
    else:
        raise ValueError(mode)
    u = f*(weights*radius[..., None]/(4*np.pi))
    da = (active*(u*y).sum(-1)[..., None]).sum(2)
    dc = (active*(u*x).sum(-1)[..., None]).sum(2)
    return _pullback(planes, da, dc, feedback)


def forecast(w, steps=1536, block=64, feedback=True, freeze=False, correction=None):
    """Freeze the estimated population gradient within each block, update moments, then move once."""
    t = np.arange(steps)
    lr = .04/np.sqrt(2) * np.minimum(t/WARMUP, 1) * np.maximum(.01**(2*t/2**20), .01)
    m = v = 0
    for start in range(0, steps, block):
        end = min(start+block, steps)
        g = teacher(w, feedback)
        if correction:
            g += confidence(w, correction, feedback)
        if freeze:
            g[:, 2:6] = 0
        b, c = .9**(end-start), .999**(end-start)
        m = b*m + (1-b)*g
        v = c*v + (1-c)*g*g
        change = (m/(1-.9**end)) / (np.sqrt(v/(1-.999**end)) + 1e-8)
        rate = lr[start:end].sum()
        w = w*(1-.001*rate) - rate*change
    return w
