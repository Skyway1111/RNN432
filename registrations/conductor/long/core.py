"""Initialization and interventions for the full schedule."""
import sys
from time import process_time
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.optimize import brentq
from az import centers as c,overlap as o,response
from az.native import kernel,F64,I32,INT
from experiments.gate_noise import policy
BASE=Path(__file__).resolve().parent
AGE=8192
TOTAL=1048576
FORK=262144
STOP=131072
KEYS=range(3330000,3330096)
TAPS=np.array([16384,32768,65536,98304,131072,139264,163840,196608,262144,393216,524288,655360,786432,1048576])
LABELS='NRFHJM'
def rates():
    n=response.rates(2,AGE,TOTAL-AGE)
    z=np.broadcast_to(n[:,None],(len(n),len(LABELS))).copy()
    h=slice(16384-AGE,STOP-AGE)
    z[h,1]=n[h][::-1]
    z[h,2]=n[h].mean()
    np.testing.assert_allclose(z[h].T.copy().mean(1),n[h].mean(),rtol=1e-14)
    return z
def transform(g):
    return np.concatenate([g,(g[...,None]/g[...,None,:]).reshape(*g.shape[:-1],4),1/g,1/g],axis=-1)
def gauge(s,g):
    a=transform(g)
    return s*np.stack([a,1/a,1/a**2],axis=-2)
def forks(s):
    g=s[1,0,:2]/s[0,0,:2]
    H=gauge(s[0],g)
    d=np.linalg.norm(H[0]-s[0,0])
    k=lambda e:np.linalg.norm(gauge(s[0],g**-e)[0]-s[0,0])-d
    if d==0:e=1.
    else:
        high=2.
        while k(high)<0:high*=2
        e=brentq(k,0.,high)
    J=gauge(s[0],g**-e)
    M=H.copy(); M[0]=s[0,0]
    np.testing.assert_allclose(d,np.linalg.norm(J[0]-s[0,0]),rtol=2e-10,atol=2e-13)
    return np.stack([H,J,M]),np.r_[g,e,d]
def evolve(seed,s,lr,taps=TAPS):
    rng=np.random.default_rng([seed,1])
    run=kernel(BASE/'long.cpp','step',(INT,INT,INT,F64,F64,F64,F64,I32,F64),*o.FLAGS)
    states=np.repeat(s[None],len(LABELS),axis=0)
    bad=np.zeros(len(states),np.int32);peak=np.zeros(len(states))
    output=np.empty((2049,len(states),3,10))
    buf=np.empty((1024*len(states),3,10))
    t=AGE
    y=[];gpar=np.zeros(4)
    for end in taps:
        arms=np.array([0,1,2] if t<FORK else [0,1,3,4,5])
        if t==FORK:
            states[3:],gpar=forks(states)
            before=states.copy()
        ns=len(arms);now=states[arms]
        win=end-2048
        if win<t:raise ValueError((t,end))
        color=np.ascontiguousarray(lr[t-AGE:end-AGE,arms])
        start=t
        a,b=bad[arms],peak[arms]
        while t<end:
            if t==win:output[0,arms]=now
            k=min(1024,end-t,win-t if win>t else end-t)
            x=rng.normal(size=(k,2,1024))
            run(t,k,ns,x,color[t-start:t-start+k],now,buf,a,b)
            if t>=win:output[1+t-win:1+t-win+k,arms]=buf[:k*ns].reshape(k,ns,3,10)
            t+=k
        bad[arms]=a;peak[arms]=b
        states[arms]=now
        assert np.isfinite(states).all()
        y.append((end,arms,output[:,arms].copy(),bad[arms],peak[arms],gpar.copy(),before.copy() if start==FORK else None))
    return y
def smoke():
    s=next(o.checkpoints(3310000,[AGE]))
    lr=rates()
    t=process_time()
    res=evolve(3310000,s,lr,[AGE+4096,AGE+8192,AGE+12288,AGE+16384])
    print('time',process_time()-t)
    init=s[None].copy()
    rng=np.random.default_rng([3310000,1])
    for end,arms,x,bad,peak,_,_ in res:
        print(end,'bad',bad,'peak',peak,flush=True)
        k=end-4096
        xx=rng.normal(size=(4096,2,1024))
        o.advance(k,init,[0],xx,np.zeros(len(xx),np.int32))
        print('native max',np.max(abs(x[-1,0]-init[0])))
        np.testing.assert_allclose(init[0],x[-1,0],rtol=1.e-8,atol=1.e-10)
    z,v=forks(res[-1][2][-1])
    print('fork',v,'norm',np.linalg.norm(z[:,0]-init[0,0],axis=-1))
    xx=np.random.default_rng(3300008).normal(size=(2048,2))
    def logit(w):return np.maximum(np.maximum(xx[:,:1]*w[:2],0)@w[2:6].reshape(2,2).T + xx[:,1:]*w[:2],0)@w[6:].reshape(2,2).T
    for m in z:np.testing.assert_allclose(logit(m[0]),logit(res[-1][2][-1,0,0]),atol=1.e-11)
if __name__=='__main__':smoke()
