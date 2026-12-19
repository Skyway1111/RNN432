"""Exploratory Z/H/I continuations. The three rules use consecutive exterior gaps."""
from math import sqrt
from pathlib import Path
import sys
import time

import numpy as np
import torch as th
from scipy.special import ndtr

from az.zoo import flat
from core import BATCH, C, FIRST, LAST, draw, fork, keys, model, rate, resume, save_state, setup, update

START = LAST[10]
POST = (128, 512, 1024, 2048, 4096, 6144, 8192)
ARMS = 'ZHI'


def gap_labels(x):
    values, positions = x.sort(dim=1, stable=True)
    upper = th.special.erfc(values[:, -6:].flip(1).double()/sqrt(2.))
    first = upper[:, :1] > upper[:, 3:6]-upper[:, 2:5]
    return th.where(first, positions[:, -1:], positions[:, -3:-2])


def smoke():
    base, rng = model(10, 0), draw(1234)
    for t in range(8):
        x = th.randn(BATCH, 10, generator=rng)
        update(base, rate(10, t), x, gap_labels(x)[:, 0])
    save_state(C/'test.pt', base, rng)
    copy, rng2 = resume(C/'test.pt')
    for t in range(8, 72):
        x = th.randn(BATCH, 10, generator=rng)
        assert th.equal(x, th.randn(BATCH, 10, generator=rng2))
        y = gap_labels(x)
        p = x.double().numpy().argsort(axis=1)[:, ::-1]
        u = ndtr(np.take_along_axis(x.double().numpy(), p, axis=1))
        want = np.where(u[:, :1]+u[:, 2:5]<1+u[:, 3:6], p[:, :1], p[:, 2:3])
        np.testing.assert_array_equal(y.numpy(), want)
        update(base, rate(10, START+t), x, y[:, t%3])
        update(copy, rate(10, START+t), x, y[:, t%3])
        np.testing.assert_array_equal(flat(base[0]), flat(copy[0]))
    print('Nonempty Z resume, 64 further updates bitwise and three Gaussian-gap labels matched')


def run(seed, horizon):
    base, rng = resume(C/f'z{seed}.pt')
    state = [base, fork(base), fork(base)]
    p0 = np.load(C/f'w10_{seed}.npz')['w'][keys(10).index(('Z', START))]
    np.testing.assert_array_equal(flat(base[0]), p0)
    w = []
    diff = np.zeros(3, np.int64)
    for t in range(horizon):
        x = th.randn(BATCH, 10, generator=rng)
        y = gap_labels(x)
        diff += (y != y.roll(-1, 1)).sum(0).numpy()
        for j, arm in enumerate(state):
            update(arm, rate(10, START+t), x, y[:, j])
        if t+1 in POST:
            for _, opt in state:
                assert all(v['step'].item() == START+t+1 for v in opt.state.values())
            w.append([flat(net) for net, _ in state])
    w = np.array(w, np.float32)
    assert np.isfinite(w).all()
    return w, diff


def pack(count, horizon, folder):
    rows = []
    for seed in range(FIRST+10, FIRST+10+count):
        with np.load(C/f'suffix{seed}.npz') as p:
            rows.append((p['w'], p['diff']))
    w, diff = map(np.stack, zip(*rows))
    assert w.shape[1] == sum(t <= horizon for t in POST)
    print('suffix Z,H,I', w.shape, 'observed fractions ZH,HI,IZ', diff.mean(0)/horizon/BATCH)
    np.savez_compressed(folder/'suffix.npz', w=w, diff=diff)


if __name__ == '__main__':
    setup()
    if sys.argv[1]=='check':
        smoke()
    elif sys.argv[1]=='pack':
        pack(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    else:
        for arg in sys.argv[2:]:
            t = time.process_time()
            w, diff = run(int(arg), int(sys.argv[1]))
            np.savez(C/f'suffix{arg}.npz', w=w, diff=diff)
            print('suffix', arg, 'cpu_s', round(time.process_time()-t, 3), flush=True)
