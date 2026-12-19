"""Orthogonal supervision, shared panels and timed experiment utilities."""
from functools import cache
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from az.field import unpack
from az.native import F64, INT, kernel

HOME = Path(__file__).resolve().parent
SAVE = HOME/'.cache'
SAVE.mkdir(exist_ok=True)
TARGET = np.eye(10)


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()[:20]


def normal(seed, n):
    return np.random.default_rng(seed).standard_normal((n, 10))


def answer(x):
    return x.argsort(axis=1, kind='stable')[:, -2]


@cache
def compiled():
    return kernel(__file__, "groups", (INT, F64, F64, INT), "-march=native")


def groups(x, full=False):
    out = np.zeros((len(x), 2+int(full), 10))
    u = np.ascontiguousarray(ndtr(x, dtype=np.float64))
    compiled()(len(x), u, out, int(full))
    return out


def hidden(w, x):
    a, r, _ = w
    h = np.zeros((len(x), len(a)))
    for t in x.T:
        h = np.maximum(h @ r.T + t[:, None]*a, 0)
    return h


def score(w, x):
    return hidden(w, x) @ w[2].T


def center(z):
    return z-z.mean(-1, keepdims=True)


def pair(y, t):
    return np.einsum('bi,bki->bk', y, t).mean(0)



def posterior_power(k):
    """E ||E[Y | k coordinates]||², uniform quantiles, L=10-k unobserved."""
    L = 10-k
    a = 2*L+k-2
    top = Fraction(2*k*L**2,a*(a+1)*(a+2))
    second = Fraction(k*(k-1),(a+1)*(a+2))
    cross = Fraction(k*(k-1)*L,9*(a+1)*(a+2))
    return top+second+(1-Fraction(2*k,10)+top+second+2*cross)/L


POWER = sum((-1)**(3-j)*comb(3,j)*posterior_power(j) for j in range(4))
DEN = float(POWER)*np.array([28,28,120])
COUNT, LATE, FIT = 48, 24, 32


def file(i):
    return SAVE/f'start{i}.npz'


def weights(i,key):
    with np.load(file(i)) as data:
        return unpack(data[key][0],16,10)


def stamp(name, vec):
    print(name, ' '.join(format(v,'.11g') for v in vec))


class Results:
    """Print observations and paired percentile bounds over independent starts."""
    def __init__(self,n):
        self.draws = np.random.default_rng(1929000).integers(n,size=(20000,n))

    def report(self,key,values,cut=None,upper=False):
        v = np.array(values,dtype=float)
        return self.reduce(key,v.mean(),v[self.draws].mean(1),v,cut,upper)

    def ratio(self,key,num,den,cut=None,upper=False):
        x,y = (np.asarray(a,dtype=float) for a in (num,den))
        if (y<=0).any():
            print('denominator<=0',key,int((y<=0).sum()),'min',y.min())
        a,b = (u[self.draws].mean(1) for u in (x,y))
        invalid = int((b<=0).sum())
        if invalid:
            print('resampled denominator<=0',key,invalid)
        with np.errstate(divide='ignore', invalid='ignore'):
            samples = np.where(b>0,a/b,np.nan)
            return self.reduce(key,x.mean()/y.mean(),samples,x/y,cut,upper)

    def reduce(self,key,m,sim,raw,cut,upper):
        lo,hi = np.quantile(sim,[.025,.975])
        verdict = ''
        if cut is not None:
            passed = (hi<cut) if upper else (lo>cut)
            verdict = ('PASS ' if passed else 'MISS ')+('<' if upper else '>')+str(cut)
        print(f'ci {key} {len(raw)} {m:.8f} {lo:.8f} {hi:.8f} '
              f'range {raw.min():.8f} {raw.max():.8f} positive {(raw>0).sum()} {verdict}'.rstrip())
        return m,lo,hi
