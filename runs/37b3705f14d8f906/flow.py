"""Live common-batch continuations and directional derivatives at ordinary training."""
import numpy as np
from scipy.special import ndtr, softmax

from az.field import pack, unpack
from base import AGE, UNIT, answer, seed
from lesson import triple


def matrices(w):
    return unpack(w,16,10)


def rate(t,age=AGE):
    k = age+t
    return .01*min(1.,k/16384)*max(.01,.01**(2*k/2**20))


ETA = np.array([rate(t) for t in range(1024)])


def inputs(i,stream,n):
    import torch
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed(i,stream))
    for _ in range(n):
        x = torch.randn((1024,10),generator=gen).double().numpy()
        yield x,UNIT[answer(x)]


def inv(v,t,age=AGE):
    return 1/(np.sqrt(v/(1-.999**(age+t)))+1e-8)


def step(state,g,t,age=AGE):
    w,m,v = state
    m = .9*m+.1*g
    v = .999*v+.001*g*g
    p = inv(v,t+1,age)
    eta = rate(t,age)
    w = (1-.001*eta)*w-eta*p*m/(1-.9**(age+t+1))
    return np.stack((w,m,v))


def tangent(d,g,dg,nxt,t):
    """Differentiate AdamW, including the live second moment."""
    w,m,v = d
    m = .9*m+.1*dg
    v = .999*v+.002*g*dg
    p = inv(nxt[2],t+1)
    ratio = np.divide(v,nxt[2],out=np.zeros_like(v),where=nxt[2]!=0)
    dm = m-.5*nxt[1]*(1-1e-8*p)*ratio
    w = (1-.001*ETA[t])*w-ETA[t]*p*dm/(1-.9**(AGE+t+1))
    return np.stack((w,m,v))


def project(f,g,p):
    d = (p*g)@g
    return g*((p*g)@f/d) if d else np.zeros_like(g)


def integrate(a,b):
    """Conditional E|b+aX|/2 and its two partial derivatives, X standard normal."""
    ab = abs(a)
    u = np.divide(b,ab,out=np.zeros_like(b),where=ab!=0)
    k = np.where(ab!=0,ndtr(u)-.5,.5*np.sign(b))
    l = np.sign(a)*np.exp(-.5*u*u)/np.sqrt(2*np.pi)
    return b*k+a*l,k,l


class Point:
    def __init__(self,w,x):
        self.a,self.r,self.o = matrices(w)
        self.x = x
        h = [np.zeros((len(x),16))]
        for token in x.T:
            s = h[-1] @ self.r.T + token[:,None]*self.a
            h.append(np.maximum(s,0.))
        self.h = h
        self.s = s
        self.masks = [v>0 for v in h[1:]]
        self.p = softmax(h[-1]@self.o.T,axis=1)

    def back(self,b,go,masks,first=None,split=False):
        """Backward from dL/ds10. first replaces the direct use of a at step ten."""
        ga = self.x[:,9]@b if first is None else first.copy()
        gr = b.T@self.h[9]
        if split:
            last = gr.copy()
        for j in range(8,-1,-1):
            b = (b@self.r)*masks[j]
            ga += self.x[:,j]@b
            if j:
                gr += b.T@self.h[j]
        g = pack((ga,gr,go))/len(self.x)
        if split:
            return g,last.ravel()/len(self.x)
        return g

    def ce(self,y,masks=None):
        masks = self.masks if masks is None else masks
        e = self.p-y
        return self.back((e@self.o)*masks[9],e.T@self.h[-1],masks)

    def force(self,T,which="V",masks=None,split=False):
        masks = self.masks if masks is None else masks
        b = T@self.o
        da = None
        if which in ("I","E","B","K"):
            bias = self.h[9]@self.r.T
            v,k,l = integrate(self.a,bias)
            if which=="E":
                v,k,l = .5*abs(self.s)-v, np.sign(self.s)*.5-k, np.sign(self.s)*(.5*self.x[:,9:])-l
            if which=="B":
                v,k,l = .5*abs(bias),np.sign(bias)*.5,0.
            if which=="K":
                v,k = v-.5*abs(bias),k-.5*np.sign(bias)
            da = (b*l).sum(0)
        elif which=="T":
            v,k = self.h[-1],masks[9]
        elif which=="L":
            v,k = .5*self.s,.5
        else:
            assert which=="V"
            v = .5*abs(self.s)
            k = .5*np.sign(self.s) if masks is self.masks else masks[9]-.5
        return self.back(b*k,T.T@v,masks,da,split)

    def linear_mean(self,T):
        b = self.h[9]@self.r.T
        return self.back(.5*(T@self.o),.5*T.T@b,self.masks,np.zeros(16),True)

    def product(self,d,y,smooth=True):
        """Hessian times d. With smooth=False retain only probability feedback."""
        da,dr,do = matrices(d)
        dh = [np.zeros_like(self.h[0])]
        for j in range(10):
            ds = dh[-1]@self.r.T + self.h[j]@dr.T + self.x[:,j:j+1]*da
            dh.append(ds*self.masks[j])
        dz = dh[-1]@self.o.T + self.h[-1]@do.T
        dp = self.p*(dz-(self.p*dz).sum(1,keepdims=True))
        go = dp.T@self.h[-1]
        if not smooth:
            return self.back((dp@self.o)*self.masks[9],go,self.masks)
        e = self.p-y
        go += e.T@dh[-1]
        b = e@self.o
        db = dp@self.o + e@do
        ga,gr = np.zeros_like(da),np.zeros_like(dr)
        for j in range(9,-1,-1):
            db *= self.masks[j]
            b *= self.masks[j]
            ga += self.x[:,j]@db
            if j:
                gr += db.T@self.h[j]+b.T@dh[j]
                db = db@self.r+b@dr
                b = b@self.r
        return pack((ga,gr,go))/len(self.x)
