"""Pointwise estimates by independent initialization, keeping all paired arms together."""
import numpy as np


def agree(x, y):
    return .5*(1+(np.sign(x)*np.sign(y)).mean(-1))


def cosine(x, y):
    xy = (x*y).sum(-1)
    den = np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1)
    return np.divide(xy,den,out=np.zeros_like(xy),where=den!=0)


def other(x):
    return (x.sum(0)-x)/(len(x)-1)


def power(x):
    return (x*x).sum(-1)


def ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y!=0)


class Boot:
    def __init__(self, n, seed=1650100):
        # Row b is the paired empirical distribution of starts for bootstrap draw b.
        idx = np.random.default_rng(seed).integers(n,size=(20000,n))
        idx += (np.arange(20000)*n)[:,None]
        self.w = np.bincount(idx.ravel(),minlength=n*len(idx)).reshape(len(idx),n)/n
        self.n = n
        self.passed = []

    def dist(self, x):
        assert x.shape == (self.n,), x.shape
        return np.r_[x.mean(),self.w @ x]

    def error(self, pred, true):
        return np.sqrt(self.dist(power(pred-true))/self.dist(power(true)))

    def line(self, name, x, test=None, computed=False):
        v = x if computed else self.dist(x)
        assert np.isfinite(v).all(), name
        lo,hi = np.quantile(v[1:], [.025,.975])
        status = ''
        if test is not None:
            op, value = test
            assert op in ('>', '<')
            ok = lo>value if op=='>' else hi<value
            self.passed.append((name,ok))
            status = f' {op}{value:g} '+('PASS' if ok else 'MISS')
        print(f'{name:38s} {v[0]: .7f} [{lo: .7f},{hi: .7f}]'+status)
        return v[0]

    def recap(self):
        print('Primary thresholds passed',sum(ok for _,ok in self.passed),'of',len(self.passed))
        print('Misses', [k for k,ok in self.passed if not ok])
