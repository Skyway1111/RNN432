"""Can any sum of pairwise scores explain how the last two inputs revise an earlier comparison?

Finding: research/findings/records.md
"""
from fractions import Fraction
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri

from az.field import center
from az.model import NAMES, load
from az.zoo import SEEDS, SEQS, checkpoint
from experiments.reversal import advance

SIGN = np.array([1., -1., -1., 1.])


class Records(NamedTuple):
    prefix: np.ndarray     # first eight values, original and swapped
    suffix: np.ndarray     # low-low, low-high, high-low, high-high
    a: np.ndarray          # index of earlier maximum, original orientation
    b: np.ndarray          # index of earlier runner-up
    gap: np.ndarray
    high: np.ndarray       # probability of a new record
    low: np.ndarray        # probability of falling below the two leaders

    def weights(self):
        return np.minimum(self.high, self.low)**2

    def margins(self, z):
        row = np.arange(len(self.a))
        raw = z[:, :, row, self.a] - z[:, :, row, self.b]
        return (raw[0]-raw[1])/2


def sample(seed, count):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 8))
    b, a = x.argsort(1)[:, -2:].T
    row = np.arange(count)
    m, s = x[row, a], x[row, b]
    y = x.copy()
    y[row, a], y[row, b] = s, m
    h, l = ndtr(-m), ndtr(s)
    low = ndtri(rng.random((count, 2))*l[:, None])
    high = -ndtri(rng.random((count, 2))*h[:, None])
    assert (low < s[:, None]).all() and (high > m[:, None]).all()
    u = np.stack([low, high])
    suffix = np.stack([np.stack([u[j, :, 0], u[k, :, 1]], 1) for j, k in product(range(2), repeat=2)])
    return Records(np.stack([x, y]), suffix, a, b, m-s, h, l)


def forward(w, q):
    h = advance(w, np.zeros((*q.prefix.shape[:2], len(w.Wi))), q.prefix)
    return advance(w, h[:, None], q.suffix[None]) @ w.Wo.T


def witness(w):
    """Evaluate one eight-sequence contrast exactly. At step t scale the hidden state by base**t."""
    base = max(float(v).as_integer_ratio()[1] for p in w for v in p.flat)
    wi, wh, wo = [(p*base).astype(np.int64).astype(object) for p in w]
    for p, q in zip((wi, wh, wo), w):
        np.testing.assert_array_equal(np.array(p, dtype=float)/base, q)

    def margin(m, s, u, v):
        h = np.zeros(len(wi), dtype=object)
        for t, x in enumerate((m, -3, 2, -2, 0, s, -4, 1, u, v)):
            h = np.maximum(wh @ h + wi*(x*base**t), 0)
        return (wo[0]-wo[5]) @ h

    f = [Fraction(margin(5, 4, i, j)-margin(4, 5, i, j), 2*base**11)
         for i, j in product([-1, 6], [3, 7])]
    bend = f[0]-f[1]-f[2]+f[3]
    assert bend < 0
    return float(bend)


def check():
    q = sample(854100, 1024)
    x = np.concatenate([np.broadcast_to(q.prefix[:, None], (2, 4, len(q.a), 8)),
                        np.broadcast_to(q.suffix[None], (2, 4, len(q.a), 2))], axis=-1)
    pair = -3*x-2*np.maximum(x[..., None, :]-x[..., :, None], 0).sum(-1)
    third, second = np.sort(x, axis=-1)[..., -3:-1].transpose(3, 0, 1, 2)
    demote = x-2*np.maximum(x-second[..., None], 0)
    clamp = demote+np.maximum(third[..., None]-x, 0)
    for v, k in [(pair, 3), (demote, 1), (clamp, 0)]:
        np.testing.assert_allclose(q.margins(v), np.array([-1, 1, 1, k])[:, None]*q.gap, atol=1e-12)
        np.testing.assert_array_equal(v.argmax(-1), x.argsort(-1)[..., -2])
    w = load("example")
    logits = advance(w, np.zeros((*x.shape[:-1], 16)), x) @ w.Wo.T
    np.testing.assert_allclose(logits, forward(w, q), atol=1e-12)
    print("Three perfect classifiers and direct forward pass checked.")
    for name in NAMES:
        print(name, "exact negative witness D rounded", f"{witness(load(name)):.9f}")


def stats(w, q):
    z = forward(w, q)
    f = q.margins(z)
    scale = q.weights()
    mixed = SIGN @ f
    rises = f[1]+f[2]-2*f[0]
    bend = center(np.einsum("i,ijk->jk", SIGN, z[0]-z[1]))
    lower = (q.high*q.low/(2*(q.high+q.low)))**2 * (bend*bend).sum(1)
    ok = []
    for j in range(3):
        targets = np.stack([q.b, q.a] if j == 0 else [q.a, q.b])
        best = np.take_along_axis(z[:, j], targets[:, :, None], axis=-1)
        ok.append(((z[:, j] >= best).sum(-1) == 1).all(0))
    strict = np.logical_and.reduce(ok)
    errors = np.stack([mixed, f[3]-(f[1]+f[2])/2, f[3], f[3]-f[1]])
    return np.vstack([scale, scale*q.gap, scale*f, scale*mixed, scale*rises, scale*strict,
                      scale*errors**2, lower])


def summary(rows):
    n = rows.shape[1]
    s, gap, q00, q01, q10, q11, bend, rises, ok, *rest = rows.mean(1)
    ratio = bend/rises
    se = (rows[6]-ratio*rows[7]).std(ddof=1)/np.sqrt(n)/abs(rises)
    return np.array([s, gap/s, q00/s, q01/s, q10/s, q11/s, bend/s, rises/s, ratio, se, ok/s,
                     *np.sqrt(np.array(rest[:4])/s), rest[-1], rows[-1].std(ddof=1)/np.sqrt(n)])


if __name__ == "__main__":
    check()
    print("Two panels of 16384 prefixes, PCG64 854000 and 854001, weighted by min(H,L)^2")
    print("seed steps mean_weight gap F00 F01 F10 F11 mixed denominator ratio SE six_strict "
          "RMSE_pair mean_single zero last lower SE")
    panels = [sample(seed, 16384) for seed in [854000, 854001]]
    for name in [*SEEDS, "example"]:
        for step in ([None] if name == "example" else SEQS):
            w = load(name) if step is None else checkpoint(name, step)
            outputs = [stats(w, q) for q in panels]
            out = summary(np.column_stack(outputs))
            print(name, "-" if step is None else step//1024, *(f"{v:.6g}" for v in out),
                  "ratios", *(f"{summary(a)[8]:.5f}" for a in outputs))
