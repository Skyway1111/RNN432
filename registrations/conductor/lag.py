from az import field,zoo
from az.model import load
import numpy as np
from pathlib import Path
from scipy.special import ndtri
from scipy.stats import qmc
from time import process_time
from functools import lru_cache
import sys
root=Path(__file__).resolve().parent
def panel(n,k,seed):
    return ndtri(qmc.Sobol(n,scramble=True,seed=seed).random_base2(k))
def masks(w,x):
    h,_=field.states(w,x)
    return (h[1:]>0),h[-1]
def impulses(w,m,block):
    a,r,o=w
    # Time, rows, units. Averages at boundaries preserve all within-block dependencies.
    n,b,d=m.shape
    p=np.zeros((1,n,d))
    for j in range(n):
        if j:p[...,:j,:]=p[...,:j,:]@r.T
        p[...,j,:]=a
        p=p*m[j,:,None]
        if (n-j-1)%block==0:p=p.mean(0,keepdims=True)
    return p[0]
def deterministic(w,m):
    a,r,o=w
    n,_,d=m.shape
    p=np.zeros((n,d))
    for j in range(n):
        p[:j]=p[:j]@r.T
        p[j]=a
        p[:j+1]*=m[j]
    return p
def center(q):
    return q-q.mean(0,keepdims=True)
def oview(w,c):
    return c@center(w.Wo).T
def invariant(w,c):
    scale=np.linalg.norm(center(w.Wo),axis=0)
    return c*scale
def teacher(w,x,h):
    n=x.shape[1]
    y=x.argsort(1)[:,-2]
    return (np.eye(n)[y]-1/n).T@(h-h.mean(0))/len(x)
def quantify(w,x):
    d,n=len(w.Wi),len(w.Wo)
    m,h=masks(w,x)
    mean=m.mean(1,keepdims=True)
    c=impulses(w,m,n)
    approx=deterministic(w,mean)
    cols=[c,approx,deterministic(w,np.full_like(mean,.5)),deterministic(w,np.broadcast_to(mean.mean(0),mean.shape)),
          *[impulses(w,m,z) for z in (2,3,5)],x.T@(h-h.mean(0))/len(x)]
    alpha=field.terms(n)[2]
    task=teacher(w,x,h)
    return np.stack([invariant(w,q) for q in cols]),np.stack([oview(w,q) for q in cols]),invariant(w,task),alpha
def metrics(v):
    from numpy.linalg import norm
    x=v[0]
    y=np.einsum('ki,jki->j',x,v)
    return np.array([norm(v,axis=(1,2))/norm(x),y/(norm(x)*norm(v,axis=(1,2))),norm(v-x,axis=(1,2))/norm(x)])
def sample(w,k):
    x=panel(10,k,866400)
    m,h=masks(w,x)
    c=impulses(w,m,10)
    np.testing.assert_allclose(impulses(w,m,1),deterministic(w,m.mean(1,keepdims=True)),atol=1e-12)
    from experiments.reversal import advance
    y=x[:16]
    Q=impulses(w,m[:,:16],10)
    for j,v in enumerate(np.eye(10)):
        def f(z):return advance(w,np.zeros((16,16)),z)
        diff=(f(y+1e-7*v)-f(y-1e-7*v))/(2e-7)
        np.testing.assert_allclose(diff.mean(0),Q[j],rtol=1e-5,atol=1e-6)
    return quantify(w,x)
def summary(time,q):
    a,o,t,g=q
    x=np.stack([metrics(z) for z in (a,o)])
    u=np.stack([metrics(z[:,:-3]) for z in (a,o)])
    y=metrics(np.concatenate([t[None],g*(a-a.mean(1,keepdims=True))]))
    print(time,'cos',x[:,1,1].round(3),'mass',x[:,0,1].round(3),'early relerr',u[:,-1,1].round(3),'alt O err',x[1,-1,2:].round(3),'readout cos',y[1,1:4].round(3))
    print('strength',np.linalg.norm(o[0],axis=1).round(3),np.linalg.norm(o[1],axis=1).round(3))
if __name__=='__main__':
    tic=process_time()
    for i in [0,1,2,3,4]:
        for step in zoo.SEQS:
            w=zoo.checkpoint(i,step)
            if 'pilot' in sys.argv:
                if step not in (0,2**22,2**24,2**30):continue
                v=sample(w,10)
            else:v=quantify(w,panel(10,13,866400))
            summary((i,step//1024),v)
        if 'pilot' in sys.argv:break
    print('CPU',process_time()-tic)
