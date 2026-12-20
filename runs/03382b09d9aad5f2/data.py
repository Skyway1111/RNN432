"""Frozen models and iid min-mass quartets. Contexts (+H, +L, -H, -L)."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import check_output

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
ROOT = 5440000
A = '144c9320f1f5ffa892745c7d0361045589662024:runs/a0f121497e34cbd7/ordinary.npz'
B = 'e446af8670b16cb9cb44cd9d18c63e25e04e9b46:runs/2231b09a2ca17ca1/'
TINY = '4d365a7b:runs/f82d2b974f008f2b/4x3.npz'
AGES = (16384, 65536, 1048576)
FRACTIONS = np.array([0., .125, .25, .5, 1.])


def archive(path):
    z = check_output(['git', 'cat-file', 'blob', path])
    print('source', path, 'sha256', sha256(z).hexdigest())
    return np.load(BytesIO(z))


def models(pilot=False):
    with archive(A) as a:
        assert np.array_equal(a['init'], 2160000 + np.arange(192))
        sel = [list(a['steps']).index(j) for j in AGES[:-1]]
        assert a['steps'][-1] == AGES[-1]
        w = np.concatenate([a['earlier'][:, sel], a['W'][:, None]], axis=1)
    if pilot:
        return np.arange(2160000, 2160016), w[:16].astype(float)
    with archive(B+'prefix.npz') as b, archive(B+'late_end.npz') as e:
        sel = [list(b['ages']).index(j) for j in AGES[:-1]]
        start = b['state'][:, sel, 0]
        end = e['w'][:128, list(e['arms']).index('N')]
        assert tuple(e['steps'][[0,-1]]) == AGES[-2:]
        assert start[:, -1].tobytes() == end[:, 0].tobytes()
        print('B 65536 byte-identical join', len(end))
    return np.r_[2160016:2160192,2322000:2322128], np.concatenate(
        [w[16:], np.concatenate([start, end[:, -1:]], axis=1)]).astype(float)


def tiny():
    with archive(TINY) as a:
        assert np.array_equal(a['init'], 5130500 + np.arange(192))
        w = a['cut'][:, :, 0]
        assert w.shape == (192, 3, 48)
        np.testing.assert_array_equal(w[:, :, 4:20], w[:, :, -16:])
        return a['init'], w[:, :, :32].astype(float)


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def draw(seed, n, length=10):
    """Condition on max in last slot by symmetry, thin by min(1, Phi(S)/Phi(-M))."""
    g = rng(seed)
    chunks, need, accepted, offered = [], n, 0, 0
    while need:
        x = g.normal(size=(need+32, length))
        i = np.arange(len(x))
        j = x.argmax(1)
        x[i, j], x[:, -1] = x[:, -1].copy(), x[i, j]
        s, m = np.partition(x[:, :-1], -2, axis=1)[:, -2:].T
        take = np.flatnonzero(g.random(len(x))*ndtr(-m) < ndtr(s))
        chunks.append(x[take[:need]])
        offered += len(x)
        accepted += len(take)
        need = max(0, need-len(take))
    x = np.concatenate(chunks)
    i = np.arange(n)
    b, a = x[:, :-1].argsort(1)[:, -2:].T
    s, m = x[i, b], x[i, a]
    y = x[:, :-1].copy()
    y[i, a], y[i, b] = s, m
    h, l = x[:, -1], ndtri(g.random(n)*ndtr(s))
    assert (h > m).all() and (s > l).all()
    diag = np.array([accepted, offered, np.mean(ndtr(-h)/ndtr(-m)), np.mean(ndtr(l)/ndtr(s))])
    return np.stack([x[:, :-1], y], 1), np.c_[h, l], np.c_[a,b,b,a], diag


class Network:
    def __init__(self, w, d=16):
        self.a = w[:d]
        self.R = w[d:d+d*d].reshape(d, d)
        self.O = w[d+d*d:].reshape(-1, d)

    def drive(self, x):
        h = np.zeros((len(x), len(self.a)))
        for v in x.T:
            h = np.maximum(0., h@self.R.T + v[:, None]*self.a)
        return h@self.R.T

    def prepare(self, data):
        p, x, *_ = data
        r = self.drive(p.reshape(-1, p.shape[-1])).reshape(len(p), 2, -1)
        v = r[:, :, None, :] + x[:, None, :, None]*self.a
        return v.reshape(len(p), 4, -1), np.abs(r[:, 0] - r[:, 1])

    def live(self, v, change=0.):
        return np.maximum(v+change, 0.)@self.O.T

    def margins(self, v, labels, change=0.):
        z = self.live(v, change)
        rows = np.arange(len(z))[:, None], np.arange(4)
        true = z[*rows, labels]
        z[*rows, labels] = -np.inf
        k = z.argmax(2)
        gaps = true - z[*rows, k]
        c = gaps.argmin(1)
        return gaps[np.arange(len(c)),c], c, k[np.arange(len(c)),c]

    def fit(self, iid, train, dose):
        """One calibration gradient. One fixed vector for all future sequences."""
        r = self.drive(iid[:, :-1])
        radius = .05*np.sqrt((r*r).mean(0))
        z = self.live(r + iid[:, -1, None]*self.a)
        top = np.sort(z, axis=1)[:, -2:]
        sigma = .25*np.sqrt(((top[:, 1]-top[:, 0])**2).mean())
        v, _ = self.prepare(train)
        gap, c, outsider = self.margins(v, train[2])
        i = np.arange(len(c))
        g = (self.O[train[2][i,c]] - self.O[outsider])*(v[i,c] > 0)
        weight = np.exp(-.5*(gap/(sigma or 1.))**2)
        proposal = np.sign(weight@g)*radius
        u, _ = self.prepare(dose)
        success = [(self.margins(u, dose[2], f*proposal)[0] > 0).mean() for f in FRACTIONS]
        k = np.argmax(success)
        return radius, FRACTIONS[k]*proposal, np.r_[sigma, FRACTIONS[k], success]


def calibration(net, i, pilot=False):
    keys = [ROOT+1000*j+i for j in (1,2,3)]
    if pilot:
        keys = [ROOT+8100+20*j+i for j in (1,2,3)]
    return net.fit(rng(keys[0]).normal(size=(2048,10)), draw(keys[1],2048), draw(keys[2],2048))
