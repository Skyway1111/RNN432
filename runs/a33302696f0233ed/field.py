"""Logit derivatives at the fork and deterministic population trajectories."""
from functools import lru_cache

import numpy as np
from scipy.special import ndtri, softmax
from scipy.stats import qmc

from az import teachers
from base import ETA, NSTEP


def sobol(seed, power):
    return ndtri(qmc.Sobol(10, scramble=True, seed=seed).random_base2(power))


def split(w):
    return w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)


def states(w, x):
    a, r, o = split(w)
    h = np.zeros((11, len(x), 16))
    for t in range(10):
        np.maximum(h[t] @ r.T + x[:, t:t+1]*a, 0, out=h[t+1])
    return h, h[-1] @ o.T


def jacobian(w, x, h):
    a, r, o = split(w)
    b = len(x)
    db = np.empty((10, b, 10, 16))
    adj = o
    for t in range(9, -1, -1):
        np.multiply(adj, (h[t+1] > 0)[:, None, :], out=db[t])
        if t:
            adj = (db[t].reshape(-1, 16) @ r).reshape(b, 10, 16)
    prev = np.concatenate((x.T[..., None], h[:-1]), axis=2)
    d = db.transpose(1, 2, 3, 0).reshape(b, 160, 10) @ prev.transpose(1, 0, 2)
    j = np.empty((b, 10, 432))
    j[:, :, :16] = d[:, :, 0].reshape(b, 10, 16)
    j[:, :, 16:272] = d[:, :, 1:].reshape(b, 10, 256)
    j[:, :, 272:] = (np.eye(10)[..., None]*h[-1][:, None, None, :]).reshape(b, 10, 160)
    return j


def blocks(x, size=1024):
    for j in range(0, len(x), size):
        yield slice(j, min(j+size, len(x)))


def curvature(w, x):
    H, K = np.zeros((2, 432, 432))
    for sl in blocks(x):
        h, z = states(w, x[sl])
        p = softmax(z, axis=1)
        j = jacobian(w, x[sl], h)
        j -= j.mean(axis=1, keepdims=True)
        m = j.reshape(-1, 432)
        K += m.T @ m
        j -= (p[:, None, :] @ j)
        j *= np.sqrt(p[..., None])
        H += m.T @ m
    return H/len(x), K/len(x)/10


def gradient(w, x, n, z=None):
    """If z is given compute ∇(logit_n−logit_z); otherwise the CE gradient at n."""
    a, r, o = split(w)
    h, u = states(w, x)
    if z is None:
        adj = softmax(u, axis=1)
        adj[np.arange(len(x)), n] -= 1
    else:
        adj = np.zeros_like(u)
        adj[np.arange(len(x)), n] += 1
        adj[np.arange(len(x)), z] -= 1
    out = np.zeros_like(w)
    ga, gr, go = split(out)
    go[:] = adj.T @ h[-1]
    back = adj @ o
    for t in range(9, -1, -1):
        back *= (h[t+1] > 0)
        ga += x[:, t] @ back
        if t:
            gr += back.T @ h[t]
            back = back @ r
    return out/len(x)


@lru_cache(maxsize=2)
def contrast_panel(seed):
    x = np.random.default_rng(seed).standard_normal((2**14, 10))
    return teachers.quartet(x)


def contrast(w):
    def one(x, y):
        return sum(gradient(w, x[i], y['N'][i], y['Z'][i]) for i in blocks(x, 4096))/16
    return np.stack([one(*contrast_panel(s)) for s in (1724000, 1724001)])


@lru_cache(maxsize=64)
def ensemble(t):
    x = sobol(1724100+t, 12)
    return x, teachers.labels(x)


def evolve(fork, teacher, forcing=None, mask=None, shadow=None, free=None):
    w, m, v = fork.astype(np.float64)
    path = []
    for t, eta in enumerate(ETA):
        x, y = ensemble(t)
        grad = gradient(w, x, y[teacher])
        m = .9*m+.1*grad
        v = .999*v+.001*grad**2
        i = NSTEP+t+1
        w = w*(1-.001*eta)-eta*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
        if free is not None:
            buf = shadow[t].copy()
            buf[free] = w[free]
            w = buf
        if forcing is not None:
            w[mask] = forcing[t, mask]
        path.append(w)
    return np.stack(path)
