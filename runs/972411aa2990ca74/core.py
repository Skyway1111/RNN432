"""Ordinary prefix, common minibatches and forecasts made before a suffix is known."""
from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from az import field, jumps, response, zoo

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
AGE, BATCH, D, N, DIM, SUB = 4096, 1024, 16, 10, 432, 272
STOP = 128
STEPS = response.rates(D, AGE, 2*STOP)
TIMES = np.array([4, 16, 64, 128])
# Bin edges for the predicted and observed norm of the scaled gradient shock.
EDGES = np.array([1.e-4, 1.e-3, 1.e-2, 1.e-1])


def seed(i, stream):
    return 1960000+1000*stream+i if i >= 0 else 1977000+100*stream-1-i


def prefix(i):
    state = zoo.training(zoo.initialize(seed(i, 0)))
    rng = torch.Generator().manual_seed(seed(i, 1))
    for _ in range(AGE):
        x = torch.randn(BATCH, N, generator=rng)
        zoo.update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
    return zoo.snapshot(state)


def network(w):
    return field.unpack(w, D, N)


def batch(rng, dtype):
    x = rng.standard_normal((BATCH, N)).astype(np.float32).astype(dtype, copy=False)
    return x, x.argsort(1, kind='stable')[:, -2]


def residuals(w, x, y):
    """Same arithmetic and dtypes in the two precision arms except the chosen float type."""
    a, r, o = w
    h = np.empty((N+1, len(x), D), dtype=x.dtype)
    h[0] = 0
    for k, col in enumerate(x.T):
        np.matmul(h[k], r.T, out=h[k+1])
        h[k+1] += col[:, None]*a
        np.maximum(h[k+1], 0, out=h[k+1])
    p = h[-1] @ o.T
    p -= p.max(1, keepdims=True)
    np.exp(p, out=p)
    p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    return h, p, h[1:] > 0


def update(state, g, t):
    """t is the one-based number of this update after the cut."""
    w, m, v = state
    eta = float(STEPS[t-1])
    m = .9*m+.1*g
    v = .999*v+.001*g*g
    w = (1-.001*eta)*w-eta*m/(1-.9**(AGE+t))/(np.sqrt(v/(1-.999**(AGE+t)))+1e-8)
    return np.stack((w, m, v))


def train(state, x, y, t, masks=None, add=None):
    w = network(state[0])
    h, p, f = residuals(w, x, y)
    g = jumps.gradient(w, x, h, p, f if masks is None else masks)
    return update(state, g if add is None else g+add, t), f


@cache
def design(dev, which, exponent):
    rng_seed = (1978000 if dev else 1966000)+which
    return ndtri(qmc.Sobol(N, scramble=True, seed=rng_seed).random_base2(exponent))


def atoms(w, s, x, count):
    """Systematic quadrature of crossing mass per token, weighting by density × scaled length."""
    h = field.states(w, x)[0]
    rows, mark = [], []
    for t in range(1, N):
        b, loss, density = jumps.boundaries(w, x, h, t)
        b *= s[:SUB]
        length = np.linalg.norm(b, axis=1)
        masses = (density*length).cumsum()/len(x)
        mass = masses[-1]/count
        k = np.searchsorted(masses, (np.arange(count)+.5)*mass, side='right')
        rows.append(b[k]*(mass/length[k])[:, None])
        mark.append(np.column_stack((np.full(count, t), k % D, abs(loss[k])*length[k]/BATCH)))
    return np.vstack(rows), np.vstack(mark)


def hazard(atoms, z):
    return BATCH*abs(z[..., :SUB] @ atoms.T).sum(-1)


def initial_risk(c, v, s, H, m):
    values, U = response.modes(H, s)
    z = response.propagate(values, STEPS[:STOP-1], AGE, moment=-(m*s) @ U/4096.) @ U.T
    hazard_by_atom = BATCH*abs(z[:, :SUB] @ c.T)
    cumulative = hazard_by_atom.sum(1).cumsum()
    risk = -np.expm1(-cumulative)
    p = np.diff(risk, prepend=0.)
    w = (p/np.maximum(1e-100, hazard_by_atom.sum(1))) @ hazard_by_atom
    site = np.bincount((D*v[:, 0]+v[:, 1]).astype(int), w, minlength=D*N)
    strength = np.bincount(np.searchsorted(EDGES, v[:, 2]), w, minlength=len(EDGES)+1)
    np.testing.assert_allclose([site.sum(), strength.sum()], risk[-1], atol=1e-12)
    return dict(risk=risk, mark=strength, site=site, size=np.linalg.norm(z, axis=1),
                power=np.sum(w*v[:, 2]**2), peak=values[0]*STEPS[0])


def freeze(i, state):
    w, m, v = state
    s = response.scale(v, AGE)
    H, _ = response.curvature(network(w), design(i < 0, 1, 11))
    c, tags = atoms(network(w), s, design(i < 0, 2, 10), 512)
    # A second integration grid for selecting alternative gates.
    q, _ = atoms(network(w), s, design(i < 0, 3, 9), 128)
    return dict(state=state, s=s, H=H, c=c, q=q, **initial_risk(c, tags, s, H, m))


def pulse_paths(g, s, H, t, horizon):
    """Forecast weight differences (in z) from one gradient injection, then ordinary training."""
    u = .1*g*s
    z = -float(STEPS[t-1])*u/(1-.9**(AGE+t))
    path = [z]
    A = H*s*s[:, None]
    for k, eta in enumerate(STEPS[t:t+horizon], 1):
        u = .9*u+.1*(z @ A)
        z = (1-.001*eta)*z-eta*u/(1-.9**(AGE+t+k))
        path.append(z)
    return np.stack(path)
