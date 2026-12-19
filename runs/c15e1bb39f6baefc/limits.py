"""Rank-only, low-information, additive and homogeneous rivals."""
import numpy as np
from scipy.special import entr, gammainc, gammaincinv, ndtr

from cases import panels
from core import teachers


def radial(x, k):
    n = x.shape[1]
    u = (x/np.linalg.norm(x, axis=1)[:, None])
    s = np.sort(u, axis=1)
    m = s[:, -1]
    l, h = (s[:, -4], s[:, -3]) if k == 'Z' else (s[:, -5], s[:, -4])

    def first(r):
        # Integrate tails without subtracting nearly equal CDFs near 1.
        sign = np.where(l >= 0, -1., 1.)
        return ndtr(-r*m) > sign*(ndtr(sign*r*h)-ndtr(sign*r*l))

    a, b = np.zeros(len(x)), np.full(len(x), 14.)
    for _ in range(40):
        t = (a+b)/2
        yes = first(t)
        a, b = np.where(yes, t, a), np.where(yes, b, t)
    assert (a[m+h <= 0] > 13.99).all()
    prob = gammainc(n/2, (a+b)**2/8)
    median = np.sqrt(2*gammaincinv(n/2, .5))
    label = teachers(median*u)[k]
    assert np.array_equal(prob > .5, label == x.argmax(1))
    max_diff = abs(gammainc(n/2, b*b/2)-gammainc(n/2, a*a/2)).max()
    assert max_diff < 1e-10
    return prob, label, max_diff


def est(x):
    return f'{x.mean():.7f} (SE {x.std(ddof=1)/np.sqrt(len(x)):.7f})'


def oracle(x, k):
    r = np.sqrt(2*gammaincinv(x.shape[1]/2, .5))
    return teachers(x*(r/np.linalg.norm(x, axis=1))[:, None])[k]


def run(n):
    seed = 929800+n
    x = np.random.default_rng(seed).normal(size=(2**18, n))
    y = teachers(x)
    u = ndtr(x)
    i = np.arange(len(x))
    a = x.argsort(1)
    top, third = a[:, -1], a[:, -3]
    m, t = u[i, top], u[i, third]
    r = (n-2)/(n-1)
    rival = {'first': top, 'third': third,
             'triangle': np.minimum(u/r, (1-u)/(1-r)).argmax(1),
             'posterior': ((1-u)*u**(n-2)).argmax(1)}
    print('PCG64', seed, 'n', n, 'rows', len(x), 'rank-only best .5')
    for key, w, d in [('M', m, n-1), ('MST', t, n-3)]:
        if d:
            threshold = 1-2**(-1/d)
            bound = .5+.5*(1+threshold)**(-d)
            rival[key] = np.where(1-m > threshold*w, top, third)
        else:
            rival[key] = y['Z']
            bound = 1.
        print(key, 'exact Bayes accuracy', bound)
        for k in ('ZH' if n > 3 else 'Z'):
            assert abs((rival[key] == y[k]).mean()-bound) < .005
    if n > 3:
        for k in 'ZH':
            p, label, error = radial(x, k)
            rival['median'+k] = label
            modal = np.maximum(p, 1-p)
            entropy = entr(p)+entr(1-p)
            print('homogeneous', k, 'accuracy', est(modal), 'CE lower', est(entropy),
                  'integrated P(first)', est(p), 'max probability bracket', error)
            assert abs((label == y[k]).mean()-modal.mean()) < .005
            assert abs(p.mean()-.5) < .005
        print('Z,H disagree', est(y['Z'] != y['H']))
    else:
        assert np.array_equal(y['Z'], oracle(x, 'Z'))
        print('Z homogeneous perfect')
    for name, pred in rival.items():
        print(name, *(k+' '+est(pred == y[k]) for k in ('NZH' if n>3 else 'NZ')))
    for k, (xx, one, two) in panels(n, 16384)[2].items():
        for teacher in ('NZH' if n>3 else 'NZ'):
            c = oracle(xx, teacher)
            score = (c == one).astype(int)-(c == two)
            print('homogeneous choice', k, teacher, 'signed', est(score.reshape(4, -1).mean(0)),
                  'strict plus/minus', *(round((score.reshape(4, -1)==v).all(0).mean(), 6) for v in (1, -1)))


if __name__ == '__main__':
    for size in (3, 10):
        run(size)
