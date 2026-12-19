"""Conditional reflection of the fourth-largest quantile in the extremal hard teacher."""
import sys
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.integrate import quad
from exchange import KEYS, ROOT
from panel import data, forward, swapped


def reflect(x):
    i = np.arange(len(x))
    m, s, t, v = x.argsort(1)[:,-1:-5:-1].T
    u = ndtr(x)
    threshold = u[i,t]
    fourth = u[i,v]
    a = threshold*(1-(fourth/threshold)**7)**(1/7)
    new = ndtri(u*np.where(u<threshold[:,None],(a/fourth)[:,None],1.))
    for j in (m,s,t):
        new[i,j] = x[i,j]
    g = u[i,m]+threshold-1
    sign = (fourth>g).astype(float)-(a>g)
    return new, sign, m, t


def check():
    h = .5**(1/7)
    exact = 1-2*(h/(2-h))**7
    cdf = lambda z: (2-z**(1/7))**-8
    area = 2*quad(lambda u:cdf(1-u)-cdf(u),0,.5,epsabs=1e-13,epsrel=1e-13)[0]
    assert abs(area-exact)<1e-12
    x = data(875108,131072)
    new, sign, m, t = reflect(x)
    y, inv, _, _ = reflect(new)
    assert np.array_equal(new.argsort(1),x.argsort(1)) and np.array_equal(sign,-inv)
    print('Z vs Zp theoretical switch, quadrature, empirical',exact,area,abs(sign).mean())
    print('Roundtrip max |x| error',abs(x-y).max(),'mean sign',sign.mean())
    assert abs(abs(sign).mean()-exact)<.005 and abs(sign.mean())<.005


def report():
    from report import line, agreement
    with np.load(ROOT/'weights.npz') as raw:
        w, hard = raw['weights'].astype(float),raw['hard'].astype(float)
    w = w[:len(hard)]
    delta = w[:,KEYS.index(('N',512))]-w[:,0]
    line('exploratory N/Zp sign match 512',agreement(delta,hard[:,0,2]-w[:,0]),.93)
    x = data(875107,16384)
    new, sign, m, t = reflect(x)
    i = np.arange(len(x))
    panels = [(x,m,t,1), (new,m,t,-1), (swapped(x,m,t),t,m,1), (swapped(new,m,t),t,m,-1)]
    def measure(w):
        values = []
        for u,a,b,f in panels:
            z = forward(w,u)
            values.append((f*sign*(z[i,a]-z[i,b])).mean())
        return [values[0],np.mean(values)]
    normal, reverse = (np.array([measure(w0) for w0 in hard[:,1,j]]) for j in [0,2])
    for j, k in enumerate(('iid','antithetic')):
        line('L Z '+k, normal[:,j])
        line('L Zp '+k, reverse[:,j])
        line('L Z−Zp '+k, (normal-reverse)[:,j], 0 if j==0 else None)


if __name__ == '__main__':
    check()
    if len(sys.argv)>1:
        report()
