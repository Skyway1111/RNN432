"""Coarse AdamW forecasts using fresh scrambled designs, independent of the training draws."""
from functools import lru_cache
from hashlib import sha256
import sys
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from az.field import direction, unpack
from az.zoo import flat, initialize
from exchange import CACHE, CUT, LR, SEED, TIMES, ranks

STOPS = TIMES[:5]
LATE = (16, 64, 128, 256)
BLOCK = 8
GRID = 875500


@lru_cache(maxsize=512)
def design(i):
    u = qmc.Sobol(11, scramble=True, seed=GRID+i).random_base2(8)
    z = ndtri(u[:, :10])
    x = np.vstack([z, -z])
    ix, v = ranks(x)
    y = np.eye(10)[ix[:, 1]]
    e, mirror = np.zeros_like(x), np.zeros_like(x)
    np.put_along_axis(e, ix, v, 1)
    np.put_along_axis(mirror, ix, v[:, ::-1], 1)
    targets = {k: t-.1 for k, t in zip('NEX', [y, e, mirror])}
    return x, targets, np.tile(np.eye(10)[(10*u[:, -1]).astype(int)], (2, 1))


def predict(state, initial, stops):
    # Optimizer stores the loss gradient. az.field works in descent coordinates.
    p, first, var = state.astype(np.float64)
    first = -first
    b, c = .9**BLOCK, .999**BLOCK
    rows = []
    for t in range(initial, initial+stops[-1], BLOCK):
        data = design(t//BLOCK)
        gv = [direction(unpack(w, 16, 10), data, arm) for w, arm in zip(p, 'NEX', strict=True)]
        g, v = np.stack(gv).transpose(1, 0, 2)
        if t == initial:
            rows.append(g)
        first = b*first + (1-b)*g
        var = c*var + (1-c)*v
        rate = sum(LR[t:t+BLOCK])
        delta = (first/(1-.9**(t+BLOCK))) / (np.sqrt(var/(1-.999**(t+BLOCK))) + 1e-8)
        p = p*(1-.001*rate)+rate*delta
        if t+BLOCK-initial in stops:
            rows.append(p)
    out = np.stack(rows)
    assert np.isfinite(out).all()
    return out


def start(seed):
    a = np.zeros((3, 3, 432))
    a[0] = flat(initialize(seed))
    return predict(a, 0, STOPS)


def suffix(state):
    return predict(np.repeat(state[:, None], 3, axis=1), CUT, LATE)


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    before = time.process_time()
    seeds = range(SEED, SEED+int(sys.argv[1]))
    pred = np.stack([start(s) for s in seeds])
    np.save(CACHE / 'forecast.npy', pred)
    print('NEX', pred.shape, 'SHA256', sha256(pred.tobytes()).hexdigest(), 'cpu', time.process_time()-before)
