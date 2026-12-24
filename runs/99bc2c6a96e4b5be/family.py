"""Grow many twins of one initialization to 2,048 on separate streams, then time them on one shared future."""
import sys
from pathlib import Path

import numpy as np

from az.learner import advance, initial
from az.panel import choices

FORK, END, STEP, CHUNK = 2048, 16384, 512, 128


def grow(j, k):
    u, g = initial(5724000 + j), np.random.default_rng([5740000 + j, k])
    for t in range(0, FORK, CHUNK):
        advance(u, t, g.standard_normal((CHUNK, 10, 1024), dtype="f"))
    return u


def curves(states, j, s, end=END):
    """Accuracy every 512 updates after the fork. Every state sees the same future s."""
    U = [u.copy() for u in states]
    g, e = np.random.default_rng([5741000 + j, s]), np.random.default_rng([5742000 + j, s])
    acc = []
    for t in range(FORK, end, CHUNK):
        x = g.standard_normal((CHUNK, 10, 1024), dtype="f")
        for u in U:
            advance(u, t, x)
        if (t + CHUNK) % STEP == 0:
            pred, y = choices(np.stack([u[0] for u in U]).astype(float), e.standard_normal((32768, 10)))
            acc.append((pred == y).mean(1))
    return np.array(acc).T


if __name__ == "__main__":
    j, block, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    S = [grow(j, k) for k in range(32 * block, 32 * block + 32)]
    np.savez(out / f"family-{j}-{block}.npz", states=np.stack(S), acc=curves(S, j, 0))
