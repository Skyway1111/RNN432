"""Runner-up labels and a disjoint hard target with the same one-input posteriors."""
from functools import lru_cache
from math import sqrt

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from az import field


def labels(x):
    """True runner-up N, calibrated alternative Z and remaining extreme C, in Gaussian units."""
    order = np.argsort(x, axis=1, kind="stable")[:, ::-1]
    a, b, c = order[:, :3].T
    u = ndtr(np.take_along_axis(x, order[:, :4], 1))
    cutoff = u[:, 3] if x.shape[1] > 3 else 0
    high = u[:, 0]+u[:, 2] < 1+cutoff
    return dict(N=b, Z=np.where(high, a, c), C=np.where(high, c, a))


def batch(x):
    """Use the upper tail in double precision when subtracting adjacent quantiles."""
    value, order = x.sort(dim=1, stable=True)
    a, b, c = order[:, -1], order[:, -2], order[:, -3]
    if x.shape[1] == 3:
        high = -value[:, -1] > value[:, -3]
    else:
        tails = torch.special.erfc(value[:, -4:].double()/np.sqrt(2))
        high = tails[:, -1] > tails[:, 0]-tails[:, 1]
    return dict(N=b, Z=torch.where(high, a, c), C=torch.where(high, c, a))


def conditional(a, b, n):
    """E[N−Z | quantiles a,b] at the two given positions. Others share the remaining mass."""
    u, t = np.minimum(a, b), np.maximum(a, b)
    d = n-3
    s = np.maximum(0, u+t-1)
    z = s**d if d else (s > 0).astype(float)
    low = z*((d+1)*(2*u-1)-d*s)
    high = u**d*((d+1)*(1-2*t)+d*u)-z*((d+1)*(1-2*t)+d*s)
    return np.where(a < b, low, high), np.where(a < b, high, low)


def pairs(x):
    """Orthogonal projection of the label difference onto all sums of pair functions."""
    n = x.shape[1]
    u = ndtr(x)
    i, j = np.triu_indices(n, 1)
    first, second = conditional(u[:, i], u[:, j], n)
    rest = -(first+second)/(n-2)
    out = np.broadcast_to(rest.sum(1, keepdims=True), x.shape).copy()
    for k, (a, b) in enumerate(zip(i, j)):
        out[:, a] += first[:, k]-rest[:, k]
        out[:, b] += second[:, k]-rest[:, k]
    return out


@lru_cache(maxsize=1024)
def design(n, seed):
    x = ndtri(qmc.Sobol(n, scramble=True, seed=seed).random_base2(8))
    x = np.vstack([x, -x])
    return x, labels(x)


def moments(w, design, use_z):
    """At this state, choose a teacher for each parameter, including its second moment."""
    x, targets = design
    h, p = field.states(w, x)

    def estimate(key):
        adj = -p
        adj[np.arange(len(x)), targets[key]] += 1
        return field.minibatch(w, x, h, adj)

    if np.all(use_z):
        return estimate("Z")
    if not np.any(use_z):
        return estimate("N")
    return np.where(use_z, estimate("Z"), estimate("N"))


def schedule(d, stop):
    base = .04/sqrt(d)

    def rate(t):
        return base*(min(1., t/16384)*max(.01, .01**(2*t/2**20)))

    t = 0
    while t < stop:
        span = min(8 if t < 4096 else 16, stop-t)
        yield span, sum(rate(i) for i in range(t, t+span))
        t += span


def forecast(w, stops, use_z, seed=929500):
    def at(model, j):
        return moments(model, design(len(w.Wo), seed+j), use_z)

    return field.evolve(w, stops, schedule(len(w.Wi), stops[-1]), at)


def quartet(x):
    """Reflect C and interchange the other two candidates, separately and together."""
    y = labels(x)
    a, b, c = (y[k] for k in "NZC")
    rows = np.arange(len(x))
    v = ndtr(np.partition(x, -4, axis=1)[:, -4]) if x.shape[1] > 3 else 0
    f = x.copy()
    f[rows, c] = ndtri(v+ndtr(-x[rows, c]))
    out = np.stack([x, f, x, f])
    out[2:, rows, a], out[2:, rows, b] = out[2:, rows, b], out[2:, rows, a]
    out = out.reshape(-1, x.shape[1])
    ref = labels(out)
    np.testing.assert_array_equal(ref["N"], np.concatenate([a, b, b, a]))
    np.testing.assert_array_equal(ref["Z"], np.concatenate([b, a, a, b]))
    np.testing.assert_array_equal(ref["C"], np.tile(c, 4))
    return out, ref
