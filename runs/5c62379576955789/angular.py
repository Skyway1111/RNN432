"""Pure triple part of a rank-count feature."""
from functools import cache

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

L,M = np.where(~np.eye(10,dtype=bool))
PHI = 1/np.sqrt(2*np.pi)


def phi(x):
    return PHI*np.exp(-x*x/2)


def one(c,r):
    z = np.sqrt(1+r*r)
    return .5*PHI-phi(c)*ndtr(-r*c)-r*PHI/z*(ndtr(z*c)-.5)


@cache
def two(a,b):
    return quad(lambda x:x*phi(x)*ndtr(-a*x)*ndtr(-b*x),0,12,epsabs=1e-14)[0]


def angular(x,cutoffs):
    u = np.maximum(x,0)
    h = np.zeros((len(x),10,10))
    m = np.zeros_like(h)
    for a in cutoffs:
        m += (x[:,None,:]>a*u[:,:,None])-ndtr(-a*u)[:,:,None]
        for b in cutoffs:
            p, q = u/a, u/b
            h += (PHI-phi(np.minimum(p[:,:,None],q[:,None,:]))
                  -one(p,b)[:,:,None]-one(q,a)[:,None,:]+two(a,b))
    m /= len(cutoffs)
    h /= len(cutoffs)**2
    k = np.arange(10)
    m[:,k,k]=h[:,k,k]=0
    return u[:,L]*m[:,L,M]*(m.sum(-1)[:,L]-m[:,L,M])-(h.sum(-1)[:,M]-h[:,M,L])
