"""Paired ratio influence, grouped over the underlying iid input, then over starts."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import t


@dataclass
class Est:
    v: float
    influence: np.ndarray

    def __sub__(self, other):
        return Est(self.v-other.v, self.influence-other.influence)

    def ci(self):
        se = self.influence.std(ddof=1)/np.sqrt(self.influence.size)
        return self.v-1.96*se, self.v+1.96*se

    def show(self):
        return ' '.join(f'{x:.7f}' for x in (self.v, *self.ci()))


def ratio(a, b=1., w=1.):
    """Last axis indexes independent units; other axes are paired observations."""
    a, b, w = np.broadcast_arrays(a, b, w)
    n = a.shape[-1]
    u = (a*w).reshape(-1, n).mean(0)
    v = (b*w).reshape(-1, n).mean(0)
    if not v.sum():
        return Est(np.nan, np.zeros_like(u))
    m = u.sum()/v.sum()
    return Est(m, (u-m*v)/v.mean())


def metrics(y, answer, p, w=1.):
    e, s, hit = y!=answer, p!=answer, y==p
    both = e & s
    tp = e & hit
    return dict(A=ratio(hit, w=w), R=ratio(tp, e, w), Q=ratio(tp, s, w),
                F1=ratio(2*tp, e.astype(int)+s, w), detectR=ratio(both, e, w),
                detectQ=ratio(both, s, w), wrong=ratio(s, w=w), false=ratio(s & ~e, w=w),
                diffwrong=ratio(both & ~hit, w=w), tp=ratio(tp, w=w))


def row(label, y, answer, p, w=1., keep=False):
    r = metrics(y, answer, p, w)
    print('metrics', label, *(f'{m.v:.7f}' for m in r.values()))
    if keep:
        return {k:r[k] for k in ('A','R','Q','F1')}


def header():
    print('metrics cols A R Q F1 detectR detectQ studentWrong falseWhenTeacherRight bothWrongDifferent sameWrong')
    print('CI cols mean low95 high95; paired across models and all views of an iid row; cluster = equal independent starts')


def counts(label, y, answer, p):
    e, s = y!=answer, p!=answer
    print('counts', label, 'n netWrong predictedWrong sameWrong bothWrongOther correctToWrong',
          y.size, e.sum(), s.sum(), np.count_nonzero(e & (p==y)),
          np.count_nonzero(e & s & (y!=p)), np.count_nonzero(~e & s))


def cluster(label, vals, draws):
    a = np.asarray(vals, float)
    v = a.mean()
    h = t.ppf(.975, len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    lo, hi = np.quantile(a[draws].mean(1), [.025, .975])
    print('cluster', label, *(f'{x:.7f}' for x in (v, v-h, v+h, lo, hi, a.min(), a.max())))
