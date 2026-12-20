"""Conditional contexts, model identities and independent physical reference."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

D = Path(__file__).resolve().parent
TMP = D / 'tmp'
BASE = ('example', 's0', 's1', 's2', 's3', 's4')
rng = np.random.default_rng


def model(b, j, root=5661000):
    with np.load('data/models.npz') as z:
        w = np.concatenate([z[f'{BASE[b]}.{key}'].ravel() for key in ('Wi','Wh','Wo')]).astype(float)
    return np.array([w, w + .004*rng([root+b, j]).standard_normal(len(w))])


def contexts(seed, n):
    z = rng(seed).standard_normal((n, 9))
    i = z.argsort(axis=1)[:, :-4:-1]
    a = np.take_along_axis(z, i, axis=1)
    return np.ascontiguousarray(np.c_[a, i])


def physical(w, rows):
    a, r, o = w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)
    z = np.ascontiguousarray(rows.reshape(-1,10).T)
    h = np.maximum(z[0,:,None] * a, 0)
    for x in z[1:]:
        h = np.maximum(h @ r.T + x[:, None]*a, 0)
    return (h @ o.T).argmax(axis=1).reshape(rows.shape[:-1])


def iid(x, u):
    # u shape (contexts, draws, 7).
    n = len(x)
    rows = np.empty(u.shape[:-1] + (10,))
    idx = x[:, 3:].astype(int)
    islow = np.ones((n,9), bool)
    islow[np.arange(n)[:,None],idx] = False
    rows[:,:,:9].transpose(0,2,1)[islow] = ndtri(u[:,:,:6] * ndtr(x[:,None,2:3])).transpose(0,2,1).reshape(n*6,-1)
    rows[np.arange(n)[:,None],:,idx] = x[:,:3,None]
    rows[:,:,9] = ndtri(u[:,:,6])
    return rows


def ideal(n=768, m=64):
    print('Ideal exact conditional mean vs a single draw, iid contexts; within, between, max cost ratio, break-even MAC')
    for b,name in enumerate(BASE):
        w = model(b,0,5660000)[1]
        x = contexts([5660010+b,0],n)
        y = []
        for h in range(2):
            rows = iid(x, rng([5660020+b,h]).random((n,m,7)))
            y.append((physical(w, rows)==rows.argsort(axis=-1)[:,:,-2]).mean(axis=1))
        a,c = y
        within = ((a+c)/2-a*c).mean()
        between = np.cov(a,c)[0,1]
        print(name,*[f'{v:.7g}' for v in (within,between,1+within/between,2880*(1+within/between))])


if __name__ == '__main__':
    ideal()
