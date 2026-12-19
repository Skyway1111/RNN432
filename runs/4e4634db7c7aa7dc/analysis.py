"""Support, control forecasts and paired statistics."""
from hashlib import sha256
from itertools import product

import numpy as np

from az import tiny
from experiments.tiny_forecast import q, score
from predict import CUT, side
from recount import labels

ORDER = (1, 0, -1, 2)
NAME = {1: '+', 0: 'b', -1: '-', 2: 't'}


def sha(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def pair(a, b):
    return np.column_stack([a, b])


def success(pred, outcome):
    return np.all(pred == outcome, axis=1)


def crossing(y):
    return y[:, 0] != y[:, 1]


def support(weights):
    n = weights.shape[:-1]
    result = np.stack([score(x) for x in weights.reshape(-1, 10)]).reshape(*n, 3)
    np.testing.assert_array_equal(result[..., 0], labels(weights))
    return result


def tally(y):
    return [int(np.sum(y == v)) for v in ORDER]


def matrix(forecast, arms):
    print('Rows F->H, columns U->D. + 0-only, b both, - 1-only, t tie-only')
    transitions = list(product(ORDER, repeat=2))
    cols = [k for k in transitions if success(arms, k).any()]
    code = lambda k: NAME[k[0]]+NAME[k[1]]
    print('     ', *(f'{code(k):>5}' for k in cols))
    for k in transitions:
        keep = success(forecast, k)
        if keep.any():
            print(f'{code(k):>5}', *(f'{sum(success(arms[keep], v)):5d}' for v in cols))


def bootstrap(x, rng):
    n, k = x.shape
    boot = np.empty((10000, k))
    for start in range(0, len(boot), 100):
        ids = rng.integers(n, size=(100, n)) + n*np.arange(100)[:, None]
        count = np.bincount(ids.ravel(), minlength=n*100).reshape(100, n)
        boot[start:start+100] = count @ x / n
    return boot


def display(name, mean, draws):
    lo, hi = np.quantile(draws, [.025, .975])
    print(f'{name:37s} {mean: .6f} [{lo: .6f}, {hi: .6f}]')


def table(title, rows, rng, ratios=None):
    x = np.column_stack(list(rows.values())).astype(float)
    print(f'\n{title}, n={len(x)}')
    if not len(x):
        return
    boot = bootstrap(x, rng)
    for j, name in enumerate(rows):
        display(name, x[:, j].mean(), boot[:, j])
    for name, (a, b) in (ratios or {}).items():
        i, j = list(rows).index(a), list(rows).index(b)
        ok = boot[:, j] > 0
        if ok.any():
            display(name, x[:, i].sum()/x[:, j].sum(), boot[ok, i]/boot[ok, j])
            if not ok.all():
                print('undefined ratio resamples', sum(~ok))


def controls(x, times, path, pred):
    lr = np.arange(CUT)
    rate = np.sum(.04/np.sqrt(2) * (lr/tiny.WARMUP) * np.power(.01, 2*lr/2**20))
    g = [tiny.teacher(x, f) for f in (True, False)]
    frozen = [side(tiny.forecast(x, feedback=f, freeze=True)) for f in (True, False)]
    step = [side(x*(1-.001*rate)-rate*v/(np.abs(v)+1e-8)) for v in g]
    obs = lambda t: pair(*(q(w) for w in path[:, np.searchsorted(times, t), :2].transpose(1, 0, 2)))
    same = lambda v: pair(v, v)
    return {'F/H': pred, 'both': np.zeros_like(pred), 'input sign': same(side(x)), 'q': same(q(x)),
            'same F/F': same(pred[:, 0]), 'same H/H': same(pred[:, 1]), 'swapped H/F': pred[:, ::-1],
            'fixed R': pair(*frozen), 'fixed g0': pair(*step), 'observed q512': obs(512),
            'observed q1024': obs(1024)}
