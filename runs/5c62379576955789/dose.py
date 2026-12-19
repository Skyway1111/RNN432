"""Training specificity in mixed activation contrasts."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr

from az.field import unpack
from triples import SAVE, TARGET, digest, center
from cubes import sample, route, diff, panel


def signal(x,ij,alt,t):
    # In the alternating sum of the target, every pair term cancels.
    idx = np.column_stack([ij,np.full(len(x),t,dtype=int)])
    rows = np.arange(len(x))[:,None]
    p,q = ndtr(x[rows,idx]),ndtr(alt)
    def f(u):
        u = u[:,:,None]
        d = (p[:,None]>u).astype(float)-(q[:,None]>u)
        d[:,np.arange(3),np.arange(3)]=1
        u = u[:,:,0]
        return u**6*(7-9*u)*d.prod(2)
    v = f(p)-f(q)
    a = np.zeros_like(x)
    a[rows,idx] = v+v.sum(1,keepdims=True)/7
    return center(a)


def measures(w,x,ij,alt,t):
    a,r,o = w
    h,v,g,other = route(w,x,ij,alt,t)
    target = signal(x,ij,alt,t)
    projected = target@o
    z = h@o.T
    q = diff(TARGET[z.argmax(-1)])
    def inn(u,v):
        return np.sum(u*v)
    s = center(v@o.T)
    e = center(g@o.T)
    return np.array([inn(target,target),inn(projected,v),inn(projected,g),inn(target,q),
                     inn(s,s),inn(e,e),inn(s,e),inn(center(z),center(z))/8])


def row(w,data,t):
    n = len(data[0])
    vals = sum(measures(w,*(a[j:j+4096] for a in data),t) for j in range(0,n,4096))
    d,i,new,c,e,f,h,q = vals
    norm = np.sqrt(q/n)
    return np.r_[d/n,i/d,(i-new)/d,new/d,c/d,i/d/norm,new/d/norm,np.sqrt(e/q),h/e,f/e]


def check():
    from itertools import combinations, chain
    x,ij,b = sample(1937510,512)
    for t in (8,9):
        tr = signal(x,ij,b,t)
        rows=np.arange(len(x))
        xx = panel(x,ij,b,t)
        prob = np.empty_like(xx)
        for k,u in enumerate(ndtr(xx)):
            idx = np.column_stack((ij,np.full(len(x),t)))
            pos = np.take_along_axis(u,idx,axis=1).argsort(1)
            ranks = np.take_along_axis(idx,pos,axis=1)
            a,b0=ranks[:,2],ranks[:,1]
            top = 7*(1-u[rows,a])*u[rows,a]**6
            snd = u[rows,b0]**7
            prob[k] = ((1-top-snd)/7)[:,None]
            prob[k,rows,a]=top
            prob[k,rows,b0]=snd
            prob[k,rows,ranks[:,0]]=0
        print('cube T check',t,np.max(abs(diff(prob)-tr)))
        np.testing.assert_allclose(tr,diff(prob),atol=3e-14)


def pilot(n,indices):
    check()
    data = sample(1937511,n)
    for i in indices:
        with np.load(SAVE/f'd{i}.npz') as src:
            for key in ('N1024','N2048','N3072','N4096','D94096','D104096'):
                w = unpack(src[key][0],16,10)
                for t in (8,9):
                    start = process_time()
                    vals = row(w,data,t)
                    print('dose',i,key,t+1,' '.join(f'{v:.5f}' for v in vals),
                          'cpu',round(process_time()-start,4))


if __name__=='__main__':
    pilot(int(sys.argv[1]),map(int,sys.argv[2:]))
