"""Fork masks, signed response forecasts and independently integrated Z training."""
from functools import lru_cache
import sys

import numpy as np
from scipy.special import ndtri, softmax
from scipy.stats import qmc

from az import field, response, teachers
from base import (AGE, POST, PRE, R, RELEASE, STOPS, read, write)

GAIN = PRE @ (1-.9**np.arange(1, len(PRE)+1))


def unpack(w):
    return field.unpack(w, 16, 10)


@lru_cache(maxsize=260)
def sobol(seed, power):
    return ndtri(qmc.Sobol(10, seed=seed, scramble=True).random_base2(power))


def gradient(w, x, y, other=None):
    a, r, o = unpack(w)
    h = np.empty((11, len(x), 16))
    h[0] = 0
    for i in range(10):
        np.maximum(h[i] @ r.T+x[:, i:i+1]*a, 0, out=h[i+1])
    if other is None:
        dz = softmax(h[-1] @ o.T, axis=1)
        dz[np.arange(len(x)), y] -= 1
    else:
        dz = np.zeros((len(x), 10))
        dz[np.arange(len(x)), y] += 1
        dz[np.arange(len(x)), other] -= 1
    da = np.zeros(16)
    dr = np.zeros((16, 16))
    back = dz @ o
    for i in range(9, -1, -1):
        back *= h[i+1] > 0
        da += x[:, i] @ back
        if i:
            dr += back.T @ h[i]
            back = back @ r
    return np.concatenate([da, dr.ravel(), (dz.T @ h[-1]).ravel()])/len(x)


@lru_cache(maxsize=2)
def contrast_panel(seed):
    x = np.random.default_rng(seed).standard_normal((16384, 10))
    return teachers.quartet(x)


def contrast(w):
    estimates = []
    for seed in (1844000, 1844001):
        x, y = contrast_panel(seed)
        estimates.append(np.mean([gradient(w, x[i:i+4096], y["N"][i:i+4096], y["Z"][i:i+4096])
                                  for i in range(0, len(x), 4096)], axis=0))
    return np.array(estimates)


def stabilize(h, p, rates):
    s = np.sqrt(p)
    v, q = np.linalg.eigh(s[:, None]*h*s)
    bound = 36/max(rates)
    n = np.sum(v > bound)
    if n:
        h = (q*np.minimum(v, bound)) @ q.T / s[:, None] / s
    return h, np.array([n, max(rates)*v[-1]])


def metric(state, age, rates, seed):
    w, _, v = state.astype(float)
    p = response.scale(v, age)**2
    h, k = response.curvature(unpack(w), sobol(seed, 13))
    k *= (p @ h.diagonal())/(p @ k.diagonal())
    h, a = stabilize(h, p, rates)
    k, b = stabilize(k, p, rates)
    return p, h, k, np.stack([a, b])


def greedy(h, p, x, pool, n):
    b = h[pool] @ x
    a = h[np.ix_(pool, pool)]+np.diag(1/(GAIN*p[pool]))
    chosen = []
    for _ in range(n):
        gain = b*b/np.where(a.diagonal() > 0, a.diagonal(), np.inf)
        gain[chosen] = -np.inf
        j = gain.argmax()
        chosen.append(j)
        v = a[:, j].copy()
        b -= v*(b[j]/v[j])
        a -= np.outer(v, v)/v[j]
    return pool[chosen]


def largest(ids, scores, n):
    return ids[np.argsort(-scores[ids], kind="stable")[:n]]


def select(seed, state):
    w = state[0].astype(float)
    p, h, _, stats = metric(state, AGE, PRE, 1844002)
    g2 = contrast(w)
    g = g2.mean(0)
    d, m = np.zeros((2, 432))
    for eta in PRE:
        m = .9*m + .1*(g+h @ d)
        d = (1-.001*eta)*d - eta*p*m
    o = largest(R, g*d, 16)
    x = np.zeros(432)
    x[o] = -d[o]
    pool = np.setdiff1d(R, o)
    s = greedy(h, p, x, pool, 4)
    other = greedy(h, p, x, np.setdiff1d(pool, s), 4)
    random = np.random.default_rng(1846000+seed%1000).choice(pool, 4, replace=False)
    return dict(O=o, S=s, D=other, G=largest(pool, abs(g), 4), U=random,
                g=g2, d=d, stats=stats)


if __name__ == "__main__":
    for seed in range(*map(int, sys.argv[1:])):
        write("mask", seed, **select(seed, read("fork", seed)["fork"]))
