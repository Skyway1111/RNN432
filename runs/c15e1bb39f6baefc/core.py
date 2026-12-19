"""Frozen design, independent NumPy teachers and CPU ARC training trajectories."""
from copy import deepcopy
from math import sqrt
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr
import torch as th

from az.zoo import flat, initialize

ROOT = Path(__file__).resolve().parent
C = ROOT/'.cache'
FIRST = 929000
BATCH = 1024
KEY = (512, 4096)
LAST = {3: 8192, 10: 12288}
WIDTH = {3: 4, 10: 16}
SAVED = (128, 256, 512, 768, 1024, 1536, 2048, 3072, *range(4096, 12289, 1024))


def setup():
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not th.cuda.is_available()
    assert th.get_default_dtype() == th.float32
    C.mkdir(exist_ok=True)


def times(n):
    t = LAST[n]-4096
    return sorted({s for s in SAVED if s <= LAST[n]} | {t+128, t+512})


def arms(n):
    return 'NZC' + ('H' if n == 10 else '')


def keys(n):
    return [('N', 0)] + [(k, t) for t in times(n)
                         for k in arms(n)+('JD' if t <= 4096 else '')+('UB' if t > LAST[n]-4096 else '')]


def rate(n, t):
    return .04/sqrt(WIDTH[n]) * (min(1., t/16384)*max(.01, .01**(2*t/2**20)))


def teachers(x):
    """Reference rule on iid or constructed rows. Break rank ties exactly as in training."""
    order = x.argsort(axis=1, kind='stable')[:, ::-1]
    m, s, t = order[:, :3].T
    u = ndtr(np.take_along_axis(x, order[:, :5], axis=1))
    v = 0 if x.shape[1] == 3 else u[:, 3]
    top = u[:, 0]+u[:, 2] < 1+v
    y = dict(N=s, Z=np.where(top, m, t), C=np.where(top, t, m))
    if x.shape[1] > 3:
        y['H'] = np.where(u[:, 0]+v < 1+u[:, 4], m, t)
    y['J'] = np.where(np.roll(top, -1), m, t)
    return y


def draw(seed):
    return th.Generator().manual_seed(seed)


def labels(x, audit=None):
    # Work in twice the Gaussian upper tail so that M near one stays precise.
    val, ind = x.sort(dim=1, stable=True)
    m, s, t = ind[:, -1], ind[:, -2], ind[:, -3]
    if x.shape[1] == 3:
        a, b = -val[:, -1], val[:, -3]
    else:
        a, _, c, d, e = th.special.erfc(val[:, -5:].flip(1).double()/sqrt(2)).unbind(1)
        b = d-c
    first = a > b
    y = dict(N=s, Z=th.where(first, m, t), C=th.where(first, t, m),
             J=th.where(first.roll(-1), m, t))
    if x.shape[1] == 10:
        y['H'] = th.where(a > e-d, m, t)
    if audit is not None:
        audit[0] += len(x)
        audit[1] += ((val[:, 1:] == val[:, :-1]).any(1)).sum().item()
        audit[2] += (a == b).sum().item()
        audit[3] += first.sum().item()
        if 'H' in y:
            audit[4] += (a == e-d).sum().item()
            audit[5] += (y['H'] == m).sum().item()
            audit[6] += (y['H'] != y['Z']).sum().item()
    return y


def model(n, seed):
    net = initialize(seed, (WIDTH[n], n))
    return net, th.optim.AdamW(net.parameters(), lr=.04/sqrt(WIDTH[n]), weight_decay=.001)


def logits(net, x):
    return net[1](net[0](x[..., None])[1][0])


def update(state, lr, x, y):
    net, opt = state
    opt.zero_grad(set_to_none=True)
    th.nn.functional.cross_entropy(logits(net, x), y).backward()
    opt.param_groups[0]['lr'] = lr
    opt.step()


def fork(state):
    clone = deepcopy(state)
    for p, q, o in zip(state[0].parameters(), clone[0].parameters(),
                       clone[1].param_groups[0]['params'], strict=True):
        assert q is o and p.data_ptr() != q.data_ptr() and th.equal(p, q)
        for k, v in state[1].state.get(p, {}).items():
            u = clone[1].state[q][k]
            assert th.equal(v, u) and v.data_ptr() != u.data_ptr()
    return clone


def save_state(path, state, rng):
    th.save((state[0].state_dict(), state[1].state_dict(), rng.get_state()), path)


def resume(path):
    net, opt = model(10, 0)
    weights, moments, stream = th.load(path, weights_only=True)
    net.load_state_dict(weights)
    opt.load_state_dict(moments)
    return (net, opt), th.Generator().set_state(stream)


def train(n, seed, stop=None):
    rng, repeat = [draw(seed+j*1000000) for j in (1, 2)]
    states = {'N': model(n, seed)}
    states.update({k: fork(states['N']) for k in arms(n)[1:]+'JD'})
    counts = np.zeros(7, np.int64)
    snaps = {('N', 0): flat(states['N'][0])}
    checkpoints = set(times(n))
    for t in range(stop or LAST[n]):
        if t == 4096:
            del states['J'], states['D']
        if t == LAST[n]-4096:
            states.update({k: fork(states['Z']) for k in 'UB'})
        x = th.randn(BATCH, n, generator=rng)
        y = labels(x, counts)
        lr = rate(n, t)
        y.update(U=y['N'], B=y['C'])
        for k, state in states.items():
            if k == 'D':
                other = th.randn(BATCH, n, generator=repeat)
                update(state, lr, other, labels(other)['Z'])
            else:
                update(state, lr, x, y[k])
        if t+1 in checkpoints:
            for k, (net, opt) in states.items():
                assert all(v['step'].item() == t+1 for v in opt.state.values())
                snaps[k, t+1] = flat(net)
    assert list(snaps) == [key for key in keys(n) if key[1] <= (stop or LAST[n])]
    w = np.stack(list(snaps.values())).astype(np.float32)
    assert np.isfinite(w).all()
    if n == 10 and seed >= FIRST+10 and stop is None:
        save_state(C/f'z{seed}.pt', states['Z'], rng)
    return w, counts


def run(stage, seed):
    for n in ((10,) if stage == "length10" else WIDTH):
        start = time.process_time()
        w, counts = train(n, seed, 1024 if stage == 'pilot' else None)
        path = C/f'w{n}_{seed}.npz'
        if stage in ("train", "length10"):
            np.savez(path, w=w, counts=counts)
        elif stage == 'replay':
            with np.load(path) as old:
                np.testing.assert_array_equal(w, old['w'])
                np.testing.assert_array_equal(counts, old['counts'])
        else:
            assert stage == 'pilot'
        print(stage, seed, n, 'snapshots', len(w), 'cpu_s', round(time.process_time()-start, 3),
              'peak_MiB', round(resource.getrusage(0).ru_maxrss/1024, 1), flush=True)


def pack(count, dest):
    for n in WIDTH:
        data = []
        for seed in range(FIRST, FIRST+count):
            with np.load(C/f'w{n}_{seed}.npz') as p:
                data.append((p['w'], p['counts']))
        w, counts = map(np.stack, zip(*data))
        assert w.shape[1] == len(keys(n))
        np.savez_compressed(dest/f'actual{n}.npz', w=w, counts=counts)
        print('packed', n, w.shape, 'rows, value ties, Z border, Z first, H border, H first, Z!=H',
              counts.sum(0))


if __name__ == '__main__':
    setup()
    if sys.argv[1] == 'pack':
        pack(int(sys.argv[2]), Path(sys.argv[3]))
    else:
        for arg in sys.argv[2:]:
            run(sys.argv[1], int(arg))
