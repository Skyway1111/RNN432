"""A lag-dependent threshold predicted by an isolated positive impulse."""
from typing import NamedTuple

import numpy as np


class Memory(NamedTuple):
    second: np.ndarray
    gap: np.ndarray
    lag: np.ndarray
    lag2: np.ndarray


def leaders(x):
    """Values in the prefix ending just before each new input, padded with zeros."""
    m = s = np.zeros(len(x))
    i = j = np.zeros(len(x), int)
    rows = []
    for v in x.T:
        rows.append((s, m-s, i, j))
        j = np.where(v >= m, i+1, np.where(v >= s, 0, j+1))
        i = np.where((v >= m) | (m == 0), 0, i+1)
        s = np.maximum(s, np.minimum(v, m))
        m = np.maximum(v, m)
    return Memory(*(np.stack(z) for z in zip(*rows)))


def pulse(w):
    """Normalized response at each gate and the matching incoming states at all delays."""
    a, r, o = w
    h = a.clip(0)
    states = []
    for _ in range(len(o)-1):
        states.append(h)
        h = (r @ h).clip(0)
    states = np.stack(states)
    gamma = np.divide(-r @ states.T, a[:, None], where=a[:, None] != 0,
                      out=np.full((len(a), len(states)), np.inf))
    return gamma, states


def threshold(mem, gamma):
    return mem.second + mem.gap * gamma[mem.lag]


def replace(w, x, ids, levels):
    """Run with external thresholds at ids, preserving every other connection."""
    a, r, o = w
    h = np.zeros((len(x), len(a)))
    for v, t in zip(x.T, levels, strict=True):
        z = h @ r.T + v[:, None]*a
        z[:, ids] = (v[:, None]-t)*a[ids]
        h = z.clip(0)
    return h @ o.T
