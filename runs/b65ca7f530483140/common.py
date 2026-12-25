"""Grow twins of one start, continue them on a shared future, exchange single units between them."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np

from az.learner import advance
from az.panel import choices

BORN, END, CHUNK, CHECK = 4096, 16384, 128, 512


def birth(start):
    s = np.zeros((3, 432), "f")
    s[0] = np.random.default_rng(start).uniform(-0.25, 0.25, 432)
    return s


def grow(start, k, redraw=0.01):
    """Sibling k of a start: a share of its birth variance redrawn, then its own data for the first 4,096 updates."""
    u, g = birth(start), np.random.default_rng([5801000, start, k])
    if redraw:
        new = np.random.default_rng([5806000, start, k]).uniform(-0.25, 0.25, 432)
        u[0] = (1 - redraw) ** 0.5 * u[0] + redraw**0.5 * new
    for t in range(0, BORN, CHUNK):
        advance(u, t, g.standard_normal((CHUNK, 10, 1024), "f"))
    return u


def future(states, start, f, begin=BORN, end=END, keep=(), rows=16384):
    """Accuracy every 512 updates on shared future f. The stream is indexed by update, so late joiners see the same batches."""
    U = [np.ascontiguousarray(s, "f").copy() for s in states]
    e, acc, kept = np.random.default_rng([5803000, start, f]), [], {}
    for t in range(begin, end, CHUNK):
        x = np.random.default_rng([5802000, start, f, t]).standard_normal((CHUNK, 10, 1024), "f")
        for u in U:
            advance(u, t, x)
        n = t + CHUNK
        if n in keep:
            kept[n] = np.stack([u.copy() for u in U])
        if n % CHECK == 0:
            p, y = choices(np.stack([u[0] for u in U]).astype(float), e.standard_normal((rows, 10)))
            acc.append((p == y).mean(1))
    return np.array(acc).T, kept


def late(acc):
    """Mean accuracy over 12,288 to 16,384, the outcome used in the parent studies."""
    return acc[:, -9:].mean(1)


def unit(i):
    """The 42 weights touching unit i."""
    m, R, O = np.zeros(432, bool), np.zeros((16, 16), bool), np.zeros((10, 16), bool)
    m[i], R[i], R[:, i], O[:, i] = True, True, True, True
    m[16:272], m[272:] = R.ravel(), O.ravel()
    return m


def activity(W, seed=5804000, rows=4096):
    """Per network and unit: share of inputs on which it is on at the last step. Unchanged by rescaling units."""
    x = np.random.default_rng(seed).standard_normal((rows, 10)).astype("f")
    W = np.asarray(W, "f")
    a, R, h = W[:, :16], W[:, 16:272].reshape(-1, 16, 16), np.zeros((len(W), rows, 16), "f")
    for t in range(10):
        z = h @ R.swapaxes(1, 2) + x[None, :, t, None] * a[:, None]
        h = np.maximum(z, 0)
    return (z > 0).mean(1)
