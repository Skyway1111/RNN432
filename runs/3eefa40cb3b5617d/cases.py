"""Fresh Gaussian draws, separate prefix and ending, official flattened parameter order."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import check_output

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
ROOT = 5500000
A = '144c9320:runs/a0f121497e34cbd7/ordinary.npz'
B = 'e446af86:runs/2231b09a2ca17ca1/'
C = '1663b34f:runs/c6cbe77dbe352517/ordinary.npz'
S = '4d365a7b:runs/f82d2b974f008f2b/4x3.npz'
GROUPS = dict(A=(0, 176), B=(176, 304), C=(304, 384), S=(384, 576))
AGES = (16384, 65536, 1048576)


def archive(path):
    data = check_output(['git', 'cat-file', 'blob', path])
    print('source', path, sha256(data).hexdigest())
    return np.load(BytesIO(data), allow_pickle=False)


def weights(group):
    if group in ('dev', 'A'):
        with archive(A) as z:
            assert np.array_equal(z['init'], np.arange(2160000, 2160192))
            j = [list(z['steps']).index(age) for age in AGES[:-1]]
            assert z['steps'][-1] == AGES[-1]
            w = np.concatenate((z['earlier'][:, j], z['W'][:, None]), axis=1)
            k = slice(16) if group == 'dev' else slice(16, None)
            return z['init'][k], w[k].astype(float)
    if group == 'B':
        with archive(B+'prefix.npz') as z, archive(B+'late_end.npz') as end:
            j = [list(z['ages']).index(age) for age in AGES[:-1]]
            w = z['state'][:, j, 0]
            late = end['w'][:128, list(end['arms']).index('N')]
            assert tuple(end['steps'][[0, -1]]) == AGES[-2:]
            assert w[:, -1].tobytes() == late[:, 0].tobytes()
            print('byte-identical M join', len(w))
            return np.arange(2322000, 2322128), np.concatenate((w, late[:, -1:]), 1).astype(float)
    if group == 'C':
        ids = np.arange(1860000, 1860080)
        with archive(C) as z:
            return ids, np.stack([z[str(i)][2] for i in ids])[:, None].astype(float)
    assert group == 'S'
    with archive(S) as z:
        assert np.array_equal(z['init'], np.arange(5130500, 5130692))
        w = z['cut'][:, 1:, 0]
        assert np.array_equal(w[:, :, 4:20], w[:, :, -16:])
        return z['init'], w[:, :, :32].astype(float)


def rng(seed, stream):
    assert ROOT <= seed < ROOT + 10000
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(stream,))))


@dataclass
class Net:
    a: np.ndarray
    R: np.ndarray
    O: np.ndarray

    @classmethod
    def read(cls, w):
        d = 16 if len(w) == 432 else 4
        a, r, o = np.split(w, [d, d*(d+1)])
        return cls(a, r.reshape(d, d), o.reshape(-1, d))

    def feed(self, x, memory=False):
        h = np.zeros((len(x), len(self.a)))
        history = [h]
        for value in x.T:
            h = np.maximum(h @ self.R.T + value[:, None] * self.a, 0.)
            if memory:
                history.append(h)
        return history if memory else h


def high(g, n, length):
    """Maximum conditional on last, thinned to the min-mass prefix law."""
    chunks = []
    while n > 0:
        x = g.standard_normal((n + 32, length))
        j = x.argmax(1)
        i = np.arange(len(x))
        x[i, j], x[:, -1] = x[:, -1].copy(), x[i, j]
        s, m = np.partition(x[:, :-1], -2, axis=1)[:, -2:].T
        keep = x[g.random(len(x))*ndtr(-m) < ndtr(s)][:n]
        chunks.append(keep)
        n -= len(keep)
    return np.concatenate(chunks)


def swap(p):
    """Uses only observed prefix. Reconstruct the partner on iid rows too."""
    other = p.copy()
    i = np.arange(len(p))
    b, a = p.argsort(1)[:, -2:].T
    other[i, a], other[i, b] = p[i, b], p[i, a]
    return np.stack((p, other), 1), np.stack((a, b), 1)


class Prefix:
    """In particular, no fields for the ending, labels or unedited winners."""
    def __init__(self, net, p):
        pp, pair = swap(p)
        self.positions = np.sort(pair, 1)
        self.ranks = np.take_along_axis(p, pair, 1)
        self.h = net.feed(pp.reshape(-1, p.shape[1])).reshape(len(p), 2, -1)
        self.r = self.h @ net.R.T
        self.box = abs(self.r[:, 0] - self.r[:, 1])
        self.length = p.shape[1]+1

    def features(self, arm):
        n = len(self.h)
        if arm in ('P', 'shuffle'):
            return np.c_[self.h.mean(1), abs(self.h[:, 0]-self.h[:, 1])]
        if arm == 'rank':
            return np.c_[self.ranks, np.eye(self.length-1)[self.positions].sum(1)]
        if arm == 'phase':
            w = 2*np.pi*self.positions[:, :, None]*np.arange(1, 3)/self.length
            return np.c_[np.cos(w).sum(1), np.sin(w).sum(1)]
        if arm == 'MS':
            return self.ranks
        if arm == 'mean':
            return self.h.mean(1)
        assert arm in ('constant', 'fraction')
        return np.empty((n, 0))

    def interval(self, net):
        x = self.ranks[:, :, None]*net.a
        lo = -self.r.min(1)-x.max(1)
        hi = -self.r.max(1)-x.min(1)
        # Strict interior prevents rounding across a knot. Zero is always legal.
        slack = 1e-10*(1+abs(self.r).max(1)+abs(x).max(1))
        allowed = (lo < -slack) & (hi > slack)
        return np.where(allowed, lo+slack, 0.), np.where(allowed, hi-slack, 0.)


class Data:
    def __init__(self, seed, counts, length, offset=0):
        q, i, j = counts
        self.counts = counts
        x = high(rng(seed, offset), q, length)
        second = np.partition(x[:, :-1], -2, axis=1)[:, -2]
        low = ndtri(rng(seed, offset+1).random(q)*ndtr(second))
        assert np.all((low < second) & (x[:, -1] > x[:, :-1].max(1)))
        self.hl = np.c_[x[:, -1], low]
        ordinary = rng(seed, offset+2).standard_normal((i, length))
        extra = rng(seed, offset+3).standard_normal((j, length))
        ii = np.arange(j)
        k = extra.argsort(1)[:, -2]
        extra[ii, k], extra[:, -1] = extra[:, -1].copy(), extra[ii, k]
        self.p = np.vstack((x[:, :-1], ordinary[:, :-1], extra[:, :-1]))
        self.last = np.r_[self.hl[:, [0, 1, 0, 1]].ravel(), ordinary[:, -1], extra[:, -1]]
        self.owner = np.r_[np.arange(q).repeat(4), np.arange(q, q+i+j)]
        self.order = np.r_[np.tile([0, 0, 1, 1], q), np.zeros(i+j, int)]

    def full(self):
        pp = swap(self.p)[0]
        return np.c_[pp[self.owner, self.order], self.last]

    def inputs(self, prefix, net):
        return prefix.r[self.owner, self.order] + self.last[:, None]*net.a

    def truth(self):
        return self.full().argsort(1)[:, -2]

    def sample_rank(self):
        q, i, j = self.counts
        return 1+(self.p[q:q+i] > self.last[4*q:4*q+i, None]).sum(1)


def strict(z, y):
    other = z.copy()
    ix = np.arange(len(z)), y
    other[ix] = -np.inf
    return (z[ix] > other.max(1)).reshape(-1, 4).all(1)
