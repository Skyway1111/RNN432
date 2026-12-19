"""Read published weights, and draw all coupled branches independently of experiments/."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import check_output
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
ARCHIVE = '6b57daa18114c821a62b16ea5f80670f62a559ee:runs/d4079411d246c87c/weights.npz'
HASH = '1bbd99bd38a4f52b49f9b2931acb7f65ab57329ba7e01f232e32f1a331d37510'
NAMES = ['example', 's0', 's1', 's2', 's3', 's4']
STATES = ['N4', 'N8', 'N16', 'N32', 'N64', 'N128', 'T64', 'C64', 'NN', 'NT', 'NC', 'TN', 'CN', 'TT']
STARTS = range(813016, 813064)


class Net(NamedTuple):
    a: np.ndarray
    R: np.ndarray
    O: np.ndarray


def zoo(name, step=None):
    key = name if step is None else f'{name}.{step*1024}'
    path = 'models' if step is None else 'checkpoints'
    with np.load(f'data/{path}.npz') as f:
        return Net(*(f[f'{key}.{k}'].astype(float) for k in ('Wi','Wh','Wo')))


def archive():
    raw = check_output(['git', 'show', ARCHIVE])
    assert sha256(raw).hexdigest() == HASH
    with np.load(BytesIO(raw)) as f:
        pre, post, extra = (f[k] for k in ['pre', 'post', 'extra'])
    assert pre.shape == (64,3,16,432) and post.shape == (64,4,5,432) and extra.shape == (64,5,432)
    # pre = N,T,C at 4096,8192,...,65536. post = NN,TN,CN,TT at +256,...,+16384,+65536.
    rows = [*pre[:,0,[0,1,3,7,15]].transpose(1,0,2), post[:,0,4], pre[:,1,15], pre[:,2,15],
            post[:,0,3], extra[:,0], extra[:,1], post[:,1,4], post[:,2,4], post[:,3,4]]
    return dict(zip(STATES, rows, strict=True))


def net(states, state, seed):
    x = states[state][seed-813000].astype(float)
    return Net(x[:16], x[16:272].reshape(16, 16), x[272:].reshape(10, 16))


def mat(x, w):
    return (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], len(w))


def step(w, h, x):
    return np.maximum(mat(h, w.R) + x[...,None]*w.a, 0.)


def run(w, x):
    h = np.zeros(x.shape[:-1]+(16,))
    for y in np.moveaxis(x, -1, 0):
        h = step(w, h, y)
    return h


def order(x):
    k = x.shape[1]
    a = np.argmax(x, axis=1)
    b = np.argpartition(x, k-2, axis=1)[:,k-2]
    i = np.arange(len(x))
    m, s = x[i,a], x[i,b]
    assert np.all(m > s)
    swapped = x.copy()
    swapped[i,b], swapped[i,a] = m, s
    return np.stack([x, swapped], 1), a, b, m, s


class Cases:
    def __init__(self, seed, size, k=6):
        rng = np.random.default_rng(seed)
        self.x, self.a, self.b, self.m, self.s = order(rng.normal(size=(size,k)))
        self.H, self.L = ndtr(-self.m), ndtr(self.s)
        self.low = ndtri(self.L[:,None]*rng.random((size,10-k)))
        self.high = -ndtri(self.H[:,None]*rng.random((size,10-k)))
        assert (self.high>self.m[:,None]).all() and (self.low<self.s[:,None]).all()
        self.u = rng.random((size,9-k))
        self.middle = self.s[:,None] + (self.m-self.s)[:,None]*self.u
        self.mass = np.minimum(self.H,self.L)**2 * self.L**(8-k)
        self.p = self.mass / self.mass.sum()

    def read(self, w):
        return w.O[self.a] - w.O[self.b]
