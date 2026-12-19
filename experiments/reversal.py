"""When does the suffix reverse two earlier scores? Compare with the sharp additive ceiling.
Finding: research/findings/reversal.md
"""
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from az.model import load
from az.zoo import SEEDS, SEQS, checkpoint


def fixed_error(k, u):
    """Unavoidable error at prefix length k, suffix length u, with a fixed prefix ranking."""
    n = k + u

    def integrand(r):
        return (k - 1) * r**(k - 2) * (1 - (u / (u + r**u))**(n - 1))

    return k * u / (n * (n - 1)) * quad(integrand, 0, 1, epsabs=1e-13)[0]


class Quartets(NamedTuple):
    prefix: np.ndarray  # original, swapped
    suffix: np.ndarray  # high, low
    target: np.ndarray  # orientation x branch x draw
    mass: np.ndarray    # branch x draw


def cases(k, u, seed, count):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, k))
    rows = np.arange(count)
    b, a = x.argsort(1)[:, -2:].T
    m, s = ndtr(x[rows, a]), ndtr(x[rows, b])
    y = x.copy()
    y[rows, a], y[rows, b] = x[rows, b], x[rows, a]
    low = rng.uniform(size=(count, u)) * s[:, None]
    high = rng.uniform(size=low.shape) * m[:, None]
    record = rng.integers(u, size=count)
    high[rows, record] = rng.uniform(m, 1)
    assert np.all((high > m[:, None]).sum(1) == 1) and np.all(low < s[:, None])
    mass = np.stack([u * (1 - m) * m**(u - 1), s**u])
    return Quartets(np.stack([x, y]), ndtri(np.stack([high, low])), np.array([[a, b], [b, a]]), mass)


def advance(w, h, x):
    for t in range(x.shape[-1]):
        h = np.maximum(h @ w.Wh.T + w.Wi * x[..., t, None], 0)
    return h


def estimate(weights, y):
    """Ratio estimate and standard error with each original prefix as an independent draw."""
    total = weights.sum(-1)
    mean = (weights * y).sum(-1) / total
    return mean, np.linalg.norm(weights * (y - mean[..., None]), axis=-1) / total


def wins(logits, target):
    chosen = np.take_along_axis(logits, target[..., None], axis=-1)
    other = np.take_along_axis(logits, target[::-1, ..., None], axis=-1)
    return (chosen - other)[..., 0], (logits >= chosen).sum(-1) == 1


def outcomes(w, q):
    h = advance(w, np.zeros((*q.prefix.shape[:-1], len(w.Wi))), q.prefix)
    final = advance(w, h[:, None], q.suffix[None])
    return wins(final @ w.Wo.T, q.target)


def measure(w, q):
    margin, ok = outcomes(w, q)
    pair = (margin > 0).all((0, 1))
    joint = ok.all((0, 1))
    assert (~joint | pair).all()
    acc, se = estimate(q.mass, ok.mean(0))
    weight = q.mass.min(0)
    positive = margin.sum((0, 1)) > 1e-10 * (1 + abs(margin).sum((0, 1)))
    rates, err = estimate(weight, np.stack([pair, joint, positive]))
    corners, _ = estimate(weight, ok)
    return *acc, *se, rates[0], rates[1], err[1], corners.prod(), rates[2]


def report(d, n, k, seed, count):
    q = cases(k, n - k, seed, count)
    error = fixed_error(k, n - k)
    weight = q.mass.min(0)
    print(f'length {n} cut {k} fixed {1-error:.9f} additive {1-error/2:.9f} D {error:.9f} '
          f'empirical {weight.mean():.6f} se {weight.std()/np.sqrt(count):.6f}')
    print('k model log2seq acc_high acc_low SEhi SElo pair4 all4 SEall4 independent positive_I')

    def row(name, t, w):
        print(k, name, t, *(f'{v:.5f}' for v in measure(w, q)))

    for model in SEEDS:
        for step in SEQS:
            row(f's{model}', step.bit_length()-1 if step else 0, checkpoint(model, step, (d, n)))
    if d == 16:
        row('example', '-', load('example'))


if __name__ == '__main__':
    seed, count = 65625, 4096
    print(f'Strict wins | {count} shared prefixes, NumPy seed {seed} | log2seq 0 = initialization')
    for d, n in ((4, 3), (16, 10)):
        for k in range(2, n):
            report(d, n, k, seed, count)
