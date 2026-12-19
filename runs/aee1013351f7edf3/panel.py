"""Paired input panels. All scores use held-out FP64 Gaussians and strict comparisons."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from exchange import ranks


def swapped(x, a, b):
    y = x.copy()
    i = np.arange(len(x))
    y[i, a], y[i, b] = x[i, b], x[i, a]
    return y


def forward(w, x):
    wi, wh, wo = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    h = np.maximum(x[:, :1]*wi, 0)
    for j in range(1, 10):
        v = h @ wh.T
        v += x[:, j:j+1]*wi
        h = np.maximum(v, 0, out=v)
    return h @ wo.T


def quartet(x, y, a, b):
    return np.stack((x, swapped(x, a, b), y, swapped(y, a, b))), np.stack((a, b, a, b)), np.stack((b, a, b, a))


def data(seed, n):
    return np.random.default_rng(seed).normal(size=(n, 10))


def change_s(x, top, random=None):
    # Keep every ordering fixed within orientation.
    m, s, t = top.T
    i = np.arange(len(x))
    a, b = ndtr(x[i, t]), ndtr(x[i, m])
    if random is None:
        lo, hi = .125, .875
    else:
        lo, hi = np.sort(np.random.default_rng(random).random((2, len(x))), axis=0)
    low, high = x.copy(), x.copy()
    low[i, s] = ndtri(a+lo*(b-a))
    high[i, s] = ndtri(a+hi*(b-a))
    return quartet(low, high, m, t)


def change_record(x, top, seed):
    # x is the L branch. With weight A, replacement gives the H term of F.
    m, s, _ = top.T
    i = np.arange(len(x))
    stream = np.random.default_rng(seed)
    j = x.argsort(1)[i, stream.integers(8, size=len(x))]
    high = x.copy()
    high[i, j] = -ndtri(ndtr(-x[i, m])*stream.random(len(x)))
    return quartet(x, high, m, s)


def corners(w, panel, weight=None):
    inputs, a, b = panel
    i = np.arange(inputs.shape[1])
    m = np.empty_like(a, dtype=float)
    win, lose = np.zeros_like(a, bool), np.zeros_like(a, bool)
    for j, x in enumerate(inputs):
        z = forward(w, x)
        za, zb = z[i, a[j]], z[i, b[j]]
        m[j] = za-zb
        win[j] = (z >= za[:, None]).sum(1)==1
        lose[j] = (z >= zb[:, None]).sum(1)==1
    delta = (m[2:]-m[:2]).mean(0)
    choice = (np.sign(m[2:])-np.sign(m[:2])).mean(0)/2
    reverse = (m[:2]>0).all(0) & (m[2:]<0).all(0)
    natural = (m[:2]<0).all(0) & (m[2:]>0).all(0)
    reverse_all = win[:2].all(0) & lose[2:].all(0)
    natural_all = lose[:2].all(0) & win[2:].all(0)
    assert not ((reverse_all & ~reverse) | (natural_all & ~natural)).any()
    def mean(y):
        return np.average(y, weights=weight)
    d = mean(delta)
    row = dict(D=d, P=mean(choice), scale=d/(2*mean(abs(m).mean(0))+1e-15),
               reverse=mean(reverse), natural=mean(natural), revAll=mean(reverse_all),
               natAll=mean(natural_all), ties=mean((m==0).mean(0)),
               full=mean(win[2:].mean(0)-win[:2].mean(0)))
    if weight is not None:
        row['Fpair'] = (delta*weight).mean()
    return row


@dataclass
class Evaluation:
    x: np.ndarray
    rank: np.ndarray
    teacher: np.ndarray
    fixed: tuple
    record: tuple
    random: tuple

    @classmethod
    def make(cls, n, offset=0):
        x = data(875100+offset, n)
        ix, teacher = ranks(x)
        return cls(x, ix, teacher, change_s(x, ix), change_record(x, ix, 875101+offset),
                   change_s(x, ix, 875102+offset))

    def score(self, w, extra=False, fixed=True):
        z = forward(w, self.x)
        choice = z.argmax(1)
        m, s, t = (np.take_along_axis(z, self.rank, 1)).T
        a, c, b = self.teacher.T
        F = (a*(s-m)+b*(s-t)).mean()
        ce = (logsumexp(z, axis=1)-s).mean()
        out = dict(accuracy=(choice==self.rank[:,1]).mean(), first=(choice==self.rank[:,0]).mean(),
                   third=(choice==self.rank[:,2]).mean(), F=F, CE=ce, ECE=ce+F,
                   XCE=ce+(b*(s-m)+a*(s-t)).mean(), logitSD=z.std(axis=1).mean(),
                   drawtie=((z==z.max(1)[:,None]).sum(1)>1).mean())
        if fixed:
            out.update(corners(w, self.fixed))
        if extra:
            out.update(('q'+k, v) for k, v in corners(w, self.record, a).items())
            out.update(('r'+k, v) for k, v in corners(w, self.random).items())
        return out, choice
