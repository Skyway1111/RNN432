"""FP64 complete-cube geometry. Sign index first, independent magnitude rows second."""
from functools import lru_cache

import numpy as np

from engine import SIGNS, width


@lru_cache(8)
def panel(seed, n):
    return np.abs(np.random.default_rng(seed).normal(size=(n,3)))


def split(w):
    d = width(w)
    a,r,o = np.split(np.asarray(w,float),[d,d*(d+1)])
    return a,r.reshape(d,d),o.reshape(3,d)


class Cube:
    def __init__(self, x, task):
        self.x = x
        self.task = task
        self.A,self.B,self.C = np.argsort(-x,axis=1,kind='stable').T
        self.r = np.arange(len(x))
        self.s = np.broadcast_to(SIGNS.prod(1)[:,None],(8,len(x)))
        if task=='N':
            self.s = self.s*SIGNS[:,self.C]
        elif task=='Q':
            self.s = -self.s
        else:
            assert task=='P'
        self.win = np.where(self.s>0,self.B,self.C)
        self.alt = self.B+self.C-self.win

    def forward(self, w):
        a,r,o = split(w)
        h = np.maximum(self.x[:,0,None]*np.array([-1.,1.])[:,None,None]*a,0)
        h = np.maximum((h@r.T).repeat(2,0)+self.x[:,1,None]*SIGNS[::2,1,None,None]*a,0)
        q = h@r.T
        last = np.maximum(q.repeat(2,0)+self.x[:,2,None]*SIGNS[:,2,None,None]*a,0)
        return last@o.T, last, h, q

    def lin(self, w):
        """T per row, terminal-only T gradient, final gate switching probability."""
        a,r,o = split(w)
        z,last,h,q = self.forward(w)
        contrast = o[self.B]-o[self.C]
        T = ((self.s[:,:,None]*last).mean(0)*contrast).mean(0)
        plus = (q+self.x[:,2,None]*a)>0
        minus = (q-self.x[:,2,None]*a)>0
        gate = plus!=minus
        slope = (self.s[1::2,:,None]*plus+self.s[::2,:,None]*minus)/2
        d = len(a)
        g = (slope*contrast).reshape(-1,d).T@h.reshape(-1,d)/(4*len(self.x))
        return T,g,gate.mean((0,1))

    def geometry(self, z):
        a,b,c = (z[:,self.r,k] for k in (self.A,self.B,self.C))
        gap = b-c
        m = self.s*gap
        t = m.mean(0)
        support = (b+c)/2-a
        demand = (t-m+2*np.maximum(-support,0)).max(0)
        return m,t,demand,support

    def measure(self, z):
        from scipy.special import logsumexp
        m,t,demand,support = self.geometry(z)
        answer = z.argmax(-1)
        winner = z.max(-1)
        ties = (z==winner[:,:,None]).sum(2)>1
        strict = (m>0)&(m/2+support>0)
        true = answer==self.win
        answers = strict.all(0)
        final = ((m[::2]+m[1::2])>0).all(0)
        loss = logsumexp(z,axis=2)-np.take_along_axis(z,self.win[:,:,None],2)[:,:,0]
        metrics = dict(S=answers.mean(),pair=(m>0).all(0).mean(),flip=final.mean(),
                       acc=true.mean(),partner=(answer==self.alt).mean(),third=(answer==self.A).mean(),
                       ties=ties.mean(),strict=strict.mean(),ce=loss.mean(),T=t.mean(),demand=demand.mean(),
                       abs=np.abs(m).mean(),q=np.sign(m).mean(),min=(t-demand).mean())
        return metrics,answer,answers
