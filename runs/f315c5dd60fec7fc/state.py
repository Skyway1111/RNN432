"""A streaming extension of the four-gate median. Positions are zero-based."""
from typing import NamedTuple

import numpy as np

from az.model import W
from az.zoo import checkpoint


class Pair(NamedTuple):
    pos: np.ndarray  # columns P, Q (estimated max and runner-up)
    val: np.ndarray


def gather(table, cols):
    return np.take_along_axis(table, cols, axis=1)


def same(a, b):
    return (a.pos == b.pos).all(1) & (a.val == b.val).all(1)


class Head:
    """g = h / |Wi|, g' = [sign(Wi) * (x - Cg)]+, logits relative to slot 0 = Dg'."""

    def __init__(self, w):
        wi, wh, wo = w
        self.s = np.sign(wi)
        self.C = -wh * abs(wi) / wi[:, None]
        self.D = (wo - wo[0]) * abs(wi)

    def knots(self, a, b):
        g = np.maximum(a[:, None] * self.s, 0)
        g = np.maximum((b[:, None] - g @ self.C.T) * self.s, 0)
        return g @ self.C.T

    def logits(self, knots, z):
        return np.maximum((z[:, None] - knots) * self.s, 0) @ self.D.T

    def larger(self, values):
        # At the rightmost knot all negative-input hinges have shut.
        k = self.knots(*values.T)
        right = self.logits(k, k.max(1))[:, 1] > 0
        return right.astype(int)

    def start(self, x):
        p = self.larger(x[:, :2])
        order = np.stack((p, 1 - p), axis=1)
        return Pair(order, gather(x, order))

    def step(self, pair, z, t):
        # Replay two survivors in chronological order. Q is the median head's
        # choice. P is the larger of the two remaining candidates.
        first = (pair.pos[:, 1] < pair.pos[:, 0]).astype(int)
        order = np.stack((first, 1 - first), axis=1)
        val = np.column_stack((gather(pair.val, order), z))
        pos = np.column_stack((gather(pair.pos, order), np.full(len(z), t)))
        q = self.logits(self.knots(val[:, 0], val[:, 1]), z).argmax(1)
        other = np.array([[1, 2], [0, 2], [0, 1]])[q]
        p = self.larger(gather(val, other))
        chosen = np.stack((other[np.arange(len(z)), p], q), axis=1)
        return Pair(gather(pos, chosen), gather(val, chosen))

    def roll(self, x, state=None, start=2):
        if state is None:
            state = self.start(x)
        for t in range(start, x.shape[1]):
            state = self.step(state, x[:, t], t)
        return state


def small(seed=0):
    return checkpoint(seed, 2**30, (4, 3))


def run(w: W, x, h=None):
    if h is None:
        h = np.zeros((len(x), len(w.Wi)))
    for token in x.T:
        h = np.maximum(h @ w.Wh.T + token[:, None] * w.Wi, 0)
    return h


def answer(w, x, h=None):
    return (run(w, x, h) @ w.Wo.T).argmax(1)
