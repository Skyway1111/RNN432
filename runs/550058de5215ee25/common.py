"""Train 432-weight learners from chosen starts on shared, replayable data."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import numpy as np

from az.learner import advance
from az.panel import choices

END, CHUNK, CHECK = 16384, 128, 512


def birth(start):
    return np.random.default_rng(start).uniform(-0.25, 0.25, 432)


def fresh(w):
    """Learner state with empty Adam moments."""
    s = np.zeros((3, 432), "f")
    s[0] = w
    return s


def live(states, stream, begin=0, end=END, keep=(), checks=None, rows=16384):
    """Train every state on the same stream. Batches are indexed by update, so runs that join late see the same data."""
    U = [np.ascontiguousarray(s, "f").copy() for s in states]
    checks = range(12288, END + 1, CHECK) if checks is None else checks
    acc, kept = [], {}
    if begin in keep:
        kept[begin] = np.stack([u.copy() for u in U])
    for t in range(begin, end, CHUNK):
        x = np.random.default_rng([5820000, stream, t]).standard_normal((CHUNK, 10, 1024), "f")
        for u in U:
            advance(u, t, x)
        n = t + CHUNK
        if n in keep:
            kept[n] = np.stack([u.copy() for u in U])
        if n in checks:
            p, y = choices(np.stack([u[0] for u in U]).astype(float), np.random.default_rng([5821000, stream, n]).standard_normal((rows, 10)))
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
