"""Exploratory extremal teacher vs complement and fourth-value mirror, same data and initial states as N."""
import sys
import time

import numpy as np
import torch as th
from exchange import CACHE
from fit import BATCH, fork, params, setup, state, step


def run(seed, pilot=False):
    models = [state(seed)]
    models.extend([fork(models[0]), fork(models[0])])
    data = th.Generator().manual_seed(seed+1000000)
    snapshots = []
    for i in range(128 if pilot else 4096):
        x = th.randn(BATCH, 10, generator=data)
        u, index = x.topk(4, dim=1)
        m, _, t, v = th.special.ndtr(u.double()).unbind(1)
        a, _, b, _ = index.unbind(1)
        first = m+t < 1+v
        z, w = th.where(first, a, b), th.where(first, b, a)
        u4 = (v/t)**7
        c = (th.relu(m+t-1)/t)**7
        zp = th.where(1-u4 > c, a, b)
        if pilot:
            assert (z!=w).all() and (z!=x.argsort(1)[:, -2]).all()
            high = ((m-v)/(1-v)-.5).abs() < ((t-v)/(1-v)-.5).abs()
            assert th.equal(first, high)
            assert th.equal(first, u4 > c)
            assert th.equal(zp==a, m+t < 1+t*(1-u4)**(1/7))
        for model, target in zip(models, [z, w, zp], strict=True):
            step(model, i, x, target)
        if i+1 in (512, 4096):
            snapshots.append(np.stack([params(pair) for pair in models]))
    if not pilot:
        assert np.isfinite(snapshots).all()
        np.save(CACHE / f'hard{seed}.npy', np.stack(snapshots))


if __name__ == '__main__':
    setup()
    for s in map(int, sys.argv[1:]):
        then = time.process_time()
        run(s, s<5)
        print('ZWZp', s, 'cpu', time.process_time()-then, flush=True)
