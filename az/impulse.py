"""Thresholds inferred from isolated inputs to a bias-free ReLU recurrence."""
from typing import NamedTuple

import numpy as np


class Leaders(NamedTuple):
    second: np.ndarray
    gap: np.ndarray
    lag: np.ndarray
    lag2: np.ndarray

    def threshold(self, gamma):
        return self.second + self.gap*gamma[self.lag]


def leaders(x):
    """Leading two positive values before each input, padded with zero if absent."""
    m = s = np.zeros(len(x))
    i = j = np.zeros(len(x), int)
    rows = []
    for v in x.T:
        rows.append((s, m-s, i, j))
        j = np.where(v >= m, i+1, np.where(v >= s, 0, j+1))
        i = np.where((v >= m) | (m == 0), 0, i+1)
        s = np.maximum(s, np.minimum(v, m))
        m = np.maximum(v, m)
    return Leaders(*(np.stack(z) for z in zip(*rows)))


def pulse(w):
    """Thresholds after one unit input followed by zero or more zeros."""
    a, r, o = w
    h = a.clip(0)
    states = np.empty((len(o)-1, len(a)))
    for row in states:
        row[:] = h
        h = (r @ h).clip(0)
    gamma = np.divide(-r @ states.T, a[:, None], where=a[:, None] != 0,
                      out=np.full((len(a), len(states)), np.inf))
    return gamma, states


def two_inputs(w, m, c):
    """Replay only the two leaders of each prefix in their original positions."""
    a, r, o = w
    h = np.zeros((*m.second.shape, len(a)))
    for lag in range(len(o)-2, -1, -1):
        rows = slice(lag+1, None)
        v = np.where(m.lag[rows] == lag, m.gap[rows]+m.second[rows], 0.)
        v += np.where(m.lag2[rows] == lag, m.second[rows], 0.)
        h[rows] = (h[rows] @ r.T + v[..., None]*a).clip(0)
    return h @ (-r[c]/a[c])


def replace(w, x, ids, levels):
    """Drive selected gates with external thresholds, leaving the rest live."""
    a, r, o = w
    h = np.zeros((len(x), len(a)))
    for v, t in zip(x.T, levels, strict=True):
        z = h @ r.T + v[:, None]*a
        z[:, ids] = (v[:, None]-t)*a[ids]
        h = z.clip(0)
    return h @ o.T
