"""Freeze all forecasts before estimating any validation targets."""
from pathlib import Path
import ctypes as ct
import hashlib
import os
import sys
import time
import numpy as np
from study import D,TMP,BASE,lib,arr,flux,solve,angular,weights,directions,fields,direct

B,J,L=16,8,384
K=12
SETUP=4096
P4=np.array([[1.],[-1.]])
lib.hits4.argtypes=[ct.c_int,arr,arr]
lib.hits4.restype=ct.c_int

def four(b,j):
    w=np.load(D/'learners.npy')[b].astype(float)
    return w+.05*np.random.default_rng([5583000+b,j]).standard_normal(36)

def ten(b):
    return weights(b)+.004*np.random.default_rng([5585000+b,0]).standard_normal(432)

def prefixes(b):
    return directions([5586000+b,0],L,10)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save(name,a):
    a=np.asarray(a)
    print(name,a.shape,digest(a))
    p=D/(name+'.npy')
    if p.exists():
        old=np.load(p)
        print('stored max discrepancy',abs(a-old).max())
        np.testing.assert_array_equal(a,old)
    else:
        np.save(p,a)

def predict(n):
    n=int(n)
    flux(n,K)
    out=[]
    inputs=[]
    t0=time.perf_counter()
    for b in range(B if n==4 else len(BASE)):
        if n==4:
            inp=np.array([four(b,j) for j in range(J)])
            a=np.array([solve(w,4,P4,K) for w in inp])
        else:
            pre=prefixes(b)
            inp=np.r_[ten(b),pre.ravel()]
            a=solve(ten(b),10,pre,K)
        inputs.append(inp)
        out.append(a)
        print('forecasts sealed',n,b,'wall',round(time.perf_counter()-t0,3))
    print('input hash',digest(inputs))
    save('p'+str(n),out)

def rescale(w,n,d,key):
    rng=np.random.default_rng(key)
    p=rng.permutation(d)
    s=2.**rng.integers(-4,5,size=d)
    wh=w[d:d+d*d].reshape(d,d)
    wo=w[d+d*d:].reshape(n,d)
    return np.r_[w[p]*s,(wh[p][:,p]*s[:,None]/s[None]).ravel(),(wo[:,p]/s).ravel()]

def hits(w,x):
    assert x.shape[0]==4 and x.shape[1]%64==0
    return lib.hits4(x.shape[1],w,x)/x.shape[1]

def quadrature(w,target):
    # Split all prefix kinks before applying 8-point composite Gauss on each arc.
    v=np.arange(9)*np.pi/4
    wi=w[:4]
    wh=w[4:20].reshape(4,4)
    for sign in (-1,1):
        a=wh@np.maximum(sign*wi,0)
        root=np.arctan2(-sign*a,wi)
        cand=np.r_[root,root+np.pi]%(2*np.pi)
        v=np.r_[v,cand[sign*np.cos(cand)>0]]
    v=np.unique(v)
    v=v[np.r_[True,np.diff(v)>1e-13]]
    node,weight=np.polynomial.legendre.leggauss(8)
    angles=[];weights=[]
    for a,b in zip(v,v[1:]):
        q=max(1,int(np.ceil(target*(b-a)/(2*np.pi*len(node)))))
        h=(b-a)/q
        angles.append((a+h*(np.arange(q)[:,None]+.5*(1+node))).ravel())
        weights.append(np.tile(weight*h/(4*np.pi),q))
    c=angular(w,np.concatenate(angles))
    z=np.concatenate(weights)
    assert abs(z.sum()-1)<1e-12
    return z@c[:,0],c[:,1].sum()+40*len(z)+1024

def smoke():
    from controls import sobol,covariance
    from az.panel import choices
    w=np.load(TMP/'pilot.npy')[0].astype(float)
    x=sobol(5580080,4,4096)
    print('hit replay',hits(w,x.T.copy()),direct(w,4,x).mean())
    assert hits(w,x.T.copy())==direct(w,4,x).mean()
    for u in (w,np.ones(36),np.zeros(36)):
        a=solve(u,4,P4,12)[:,0].mean()
        print('smoke',covariance(u),a,quadrature(u,16384))
        assert abs(a-quadrature(u,4096)[0])<1e-4
    print('gauge',solve(rescale(w,4,4,5580081),4,P4)[:,0]-solve(w,4,P4)[:,0])
    w=weights(0)
    x=np.random.default_rng(5580082).normal(size=(16384,10))
    pred,true=choices(w,x)
    print('choices check',np.count_nonzero((pred==true)!=direct(w,10,x)))
    np.testing.assert_array_equal(pred==true,direct(w,10,x))
    print('angles',flux(4,K)[1])

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
