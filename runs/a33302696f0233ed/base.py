"""Shared parameters and the stock training fork. All paths are private to the run."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import os

import numpy as np
import torch

from az import teachers, zoo

assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OPENBLAS_NUM_THREADS'] == '1'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
PILOT = 1739000
START = 1720000
COUNT = 128
NSTEP, T, B = 4096, 64, 1024
R = slice(16, 272)
RID = np.arange(432)[R]
ETA = np.array([.01*(min(1., i/16384)*max(.01, .01**(2*i/2**20)))
                for i in range(NSTEP, NSTEP+T)])
OBS = [1, 4, 8, 16, 32, 64]
OBSIX = np.array(OBS)-1


def digest(*a):
    h = sha256()
    for v in a:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def log(*a):
    print(f'{process_time():7.2f}s', *a, flush=True)


def path(what, seed):
    return CACHE / f'{what}{seed}.npz'


def data(what, seed):
    with np.load(path(what, seed)) as d:
        return dict(d)


def save(what, seed, **arrays):
    assert all(np.isfinite(a).all() for a in arrays.values())
    target = path(what, seed)
    tmp = target.with_suffix('.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(target)


def generator(seed):
    return torch.Generator().manual_seed(seed)


def draw(rng):
    x = torch.randn(B, 10, generator=rng)
    return x, teachers.batch(x)


def params(state):
    return list(state[0].parameters())


def vector(state):
    return torch.cat([p.detach().view(-1) for p in params(state)])


def pack(state):
    opt = state[1]
    return np.stack([vector(state).numpy()] + [
        torch.cat([opt.state[p][name].view(-1) for p in params(state)]).numpy()
        for name in ('exp_avg', 'exp_avg_sq')])


def prefix(seed, stop=NSTEP):
    state = zoo.training(zoo.initialize(seed))
    rng = generator(seed+1000)
    for _ in range(stop):
        x, y = draw(rng)
        zoo.update(state, x, y['N'])
    return state, rng


def store(seed):
    state, rng = prefix(seed)
    fork, rg = pack(state), rng.get_state().numpy()
    save('fork', seed, fork=fork, rg=rg)
    log('fork', seed, digest(fork, rg))


def restore(seed, batch):
    state = zoo.training(zoo.initialize(seed))
    net, opt, schedule = state
    for p in params(state):
        p.grad = torch.zeros_like(p)
    opt.step()
    schedule.step()
    for p, (w, m, v) in zip(params(state), torch.from_numpy(batch['fork']).split([16, 256, 160], 1)):
        p.detach().copy_(w.view_as(p))
        opt.state[p]['step'].fill_(NSTEP)
        opt.state[p]['exp_avg'].copy_(m.view_as(p))
        opt.state[p]['exp_avg_sq'].copy_(v.view_as(p))
    schedule.last_epoch = NSTEP-1
    schedule.step()
    assert opt.param_groups[0]['lr'] == ETA[0]
    return state, generator(0).set_state(torch.from_numpy(batch['rg']))


def smoke():
    from copy import deepcopy
    import scipy
    import resource
    print('versions', torch.__version__, np.__version__, scipy.__version__,
          'threads', torch.get_num_threads(), torch.get_num_interop_threads())
    state, rng = prefix(PILOT, 4)
    clone = deepcopy(state)
    x, y = draw(rng)
    gold = teachers.labels(x.numpy().astype(float))
    assert all(np.array_equal(y[k], gold[k]) for k in 'NZC')
    assert not (y['N']==y['Z']).any()
    for st in (state, clone):
        zoo.update(st, x, y['N'])
    np.testing.assert_array_equal(pack(state), pack(clone))
    print('smoke pass', digest(pack(state)), 'KiB', resource.getrusage(0).ru_maxrss)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        smoke()
    else:
        for seed in range(*map(int, sys.argv[1:])):
            store(seed)
