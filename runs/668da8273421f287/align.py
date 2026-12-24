"""Relabel hidden units in every matrix (same network) or only in the recurrent one (same contents, new alignment)."""
import sys
from pathlib import Path

import numpy as np

from az.learner import initial
from transplant import race


def relabel(state, p, everywhere):
    u = state.copy()
    u[0, 16:272] = state[0, 16:272].reshape(16, 16)[np.ix_(p, p)].ravel()
    if everywhere:
        u[0, :16] = state[0, :16][p]
        u[0, 272:] = state[0, 272:].reshape(10, 16)[:, p].ravel()
    return u


def forward(w, x):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    h = np.zeros((len(x), 16))
    for v in x.T:
        h = np.maximum(h @ R.T + v[:, None] * a, 0)
    return h @ O.T


for n in map(int, sys.argv[2:]):
    base = initial(int(np.load(Path(sys.argv[1]) / f"seed-{n}.npz")["seed"]))
    g = np.random.default_rng(5734000 + n)
    p = np.arange(16)
    while (p == np.arange(16)).any():
        p = g.permutation(16)
    same, moved = relabel(base, p, True), relabel(base, p, False)
    x = g.standard_normal((256, 10))
    ref = forward(base[0].astype(float), x)
    assert np.allclose(ref, forward(same[0].astype(float), x), atol=1e-12)
    assert not np.allclose(ref, forward(moved[0].astype(float), x), atol=1e-3)
    np.savez(Path(sys.argv[1]) / f"align-{n}.npz", clock=race([same, moved], 0, [5730000 + n], [5731000 + n]))
