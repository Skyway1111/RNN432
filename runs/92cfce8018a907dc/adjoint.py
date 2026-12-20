"""Conditional controls for second argmax. Arrays are in chronological free-slot order."""
import ctypes as ct
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr as F, ndtri as Q

DIR = Path(__file__).resolve().parent
DATA = DIR.parents[1] / 'data'
BASES = ('example', 's0', 's1', 's2', 's3', 's4')
SCALES = [0., .002, .004]
rng = np.random.default_rng
with np.load(DATA / 'models.npz') as bank:
    W = [np.concatenate([bank[b+'.'+k].ravel() for k in ('Wi','Wh','Wo')]) for b in BASES]


def weights(b, j, s, pilot=False):
    key = 5610000 if pilot else 5611000
    return W[b] + s*rng([key+b, j]).standard_normal(432)


def unpack(w):
    return w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)


def panel(w, x):
    """FP64 native ten-way decisions, arbitrary batch shape."""
    f = ct.CDLL(str(DIR / '.tmp/panel.so')).choices
    f.argtypes = [ct.c_int,ct.c_int]+[ct.c_void_p]*4
    f.restype = None
    n = x.size//10
    assert w.shape==(432,) and w.flags.c_contiguous and w.dtype == float
    assert x.shape[-1]==10 and n%32==0
    u = np.ascontiguousarray(x.reshape(n,10).T, float)
    pred, y = np.empty((2,n), np.int32)
    f(1,n,w.ctypes.data,u.ctypes.data,pred.ctypes.data,y.ctypes.data)
    return pred.reshape(x.shape[:-1]), y.reshape(x.shape[:-1])


class Context(NamedTuple):
    top: np.ndarray
    free: np.ndarray
    v: np.ndarray

    @property
    def n(self):
        return len(self.top)

    @property
    def i(self):
        return np.arange(self.n)

    @property
    def y(self):
        return self.top[:,1]

    @property
    def p(self):
        return F(self.v[:,-1])

    def assemble(self, low):
        x = np.empty(low.shape[:-1]+(10,))
        x[self.i[:,None],self.top] = self.v
        x[self.i[:,None],self.free] = low
        return x

    def lower(self, z):
        return Q(self.p[:,None,None]*F(z))

    def inputs(self, z):
        # z and low are [context, replicate, free slot]
        x = np.empty((self.n,10,z.shape[1]))
        x[self.i[:,None],self.top] = self.v[...,None]
        x[self.i[:,None],self.free] = self.lower(z).transpose(0,2,1)
        return x.transpose(0,2,1)


def contexts(x):
    order = np.argsort(x,axis=1)[:,::-1]
    top = order[:,:3]
    return Context(top, np.sort(order[:,3:],axis=1), np.take_along_axis(x,top,axis=1))


def score(w, x, y, reverse=False):
    u, R, O = unpack(w)
    h = np.maximum(x[:,0,None]*u,0.)
    route = [h>0] if reverse else None
    for t in range(1,10):
        h = np.maximum(h@R.T + x[:,t,None]*u,0.)
        if reverse:
            route.append(h>0)
    L = h @ O.T
    i = np.arange(len(y))
    s = L[i,y]
    L[i,y] = -np.inf
    r = L.argmax(1)
    a = s - L[i,r]
    if not reverse:
        return a
    g = O[y] - O[r]
    jac = np.empty_like(x)
    for t in range(9,-1,-1):
        g *= route[t]
        jac[:,t] = g @ u
        if t:
            g = g @ R
    return a, jac, r, np.stack(route,1)


def norm(b):
    return np.sqrt(np.einsum('ij,ij->i',b,b))


def probit(a, s):
    return F(a/np.maximum(s, 1.e-100))


def linear(a, b, z, k, tie=None, s=None):
    """Return surrogate conditional mean and its residual, same anchor for all replicates."""
    r = norm(b)
    if s is None:
        s = k*r
    m = probit(a, np.hypot(s,r))
    f = a[:,None]+np.einsum('ij,ikj->ik',b,z)
    h = probit(f,s[:,None]) if k or np.any(s) else (f>0).astype(float)
    if tie is not None:
        c = (r==0)&(a==0)
        h[c] = tie[c,None]
        m[c] = tie[c]
    return m, h-m[:,None]


def anchor(w, c, span=None, slope=True):
    p = c.p[:,None]
    u = np.full((c.n,c.free.shape[1]),.5)
    width = np.ones_like(u)
    if span is not None:
        lo,hi = span
        u[:,0] = .5*(lo+hi)
        width[:,0] = hi-lo
    low = Q(p*u)
    x = c.assemble(low)
    if not slope:
        return score(w,x,c.y)
    a,g,r,route = score(w,x,c.y,True)
    dx = width*p*np.exp(.5*low**2)
    return a, np.take_along_axis(g,c.free,axis=1)*dx, r, route


def signsplit(w,c,z,k):
    q = np.minimum(.5/c.p,1.)
    # For T<=0 both evals use the unsplit anchor and the second has mass zero.
    v = F(z[:,:,0])
    m = np.zeros(c.n)
    h = np.empty_like(v)
    for lo,hi,p,mask in ((0,q,q,v<q[:,None]),(np.where(q==1,0,q),1,1-q,v>=q[:,None])):
        a,b,r,_ = anchor(w,c,(lo,hi))
        zz = z.copy()
        u = (v-np.asarray(lo).reshape(-1,1))/np.asarray(hi-lo).reshape(-1,1)
        zz[:,:,0] = Q(np.where(mask,u,.5))
        mt,dt = linear(a,b,zz,k,c.y<r)
        h[mask] = (dt+mt[:,None])[mask]
        m += mt*p
    return m,h-m[:,None]


def fourth(w,c,z,k,bins=1):
    """Disintegrate the largest lower by slot and equal-mass CDF bin, remap six others."""
    n,r,_ = z.shape
    u = F(z)
    j = u.argmax(2)
    f = u.max(2)
    bidx = np.minimum((bins*f**7).astype(int), bins-1)
    row,rep = np.indices(j.shape)
    m = np.zeros(n)
    h = np.empty_like(f)
    for b in range(bins):
        u4 = ((b+.5)/bins)**(1/7)
        p4 = c.p*u4
        x4 = Q(p4)
        x5 = Q(.5*p4)
        for t in range(7):
            others = np.delete(np.arange(7),t)
            low = np.broadcast_to(x5[:,None],(n,7)).copy()
            low[:,t] = x4
            a,g,rival,_ = score(w,c.assemble(low),c.y,True)
            g = np.take_along_axis(g,c.free,axis=1)
            # d(v=P(X<=fourth))/dz4 at median, with common normal density canceled.
            dv = c.p / (7*bins*u4**6)
            beta = g*(p4*np.exp(.5*x5**2))[:,None]
            beta[:,t] = (g[:,t]*np.exp(.5*x4**2)+.5*g[:,others].sum(1)*np.exp(.5*x5**2))*dv
            sigma = norm(beta)
            m += probit(a, np.hypot(sigma,k*sigma))/(7*bins)
            take = (j==t)&(bidx==b)
            i,l = row[take], rep[take]
            v = u[i,l]/f[take,None]
            v[:,t] = bins*f[take]**7-b
            val = a[i]+np.einsum('ij,ij->i',beta[i],Q(v))
            h[take] = probit(val,k*sigma[i])
    return m,h-m[:,None]
