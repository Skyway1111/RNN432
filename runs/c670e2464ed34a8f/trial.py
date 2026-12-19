"""Native FP64 paired radial trials. Order neurons by input sign only at the fork."""
from functools import cache
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eigh
from scipy.special import gamma

from az.native import F64, I32, INT, kernel

ROOT=Path(__file__).resolve().parent
TMP=ROOT/"_private"
AGE=(2048,8192)
TAPS=(0,16,64,256,1024,2048,4096)
LAWS="NLHSQ"
TWINS="AB"
SIG=np.array([1.,-1.])
PERM=[1,0,5,4,3,2,7,6,9,8]
DIAG="ce g step p0 p1 pt2 g2 step2 err init_ce init_g init_u edit gaps clamp invalid p20 p21 ved skew".split()


def quad_law():
    # Integrate Rayleigh divided by r by a three-node Gaussian rule.
    k=np.arange(-1,5)
    moments=2.**(k/2)*gamma(1+k/2)
    i=np.add.outer(np.arange(3),np.arange(3))
    r=eigh(moments[i+1],moments[i],eigvals_only=True)
    p=np.linalg.solve(r[None]**np.arange(3)[:,None],moments[1:4])
    assert np.max(abs(r**k[:,None]@p-moments))<1e-12
    return r,p


NODES,PROB=quad_law()
CUT=-2*np.log1p(-PROB.cumsum()[:-1])


def radial_pair(n,alpha):
    mu=np.sqrt(2.)*gamma((n+1)/2)/gamma(n/2)
    lo=mu*alpha
    hi=mu+(n-mu**2)/(mu-lo)
    p=(hi-mu)/(hi-lo)
    return np.array([lo,hi])/np.sqrt(n),np.array([p,1-p])


def twin_laws(n):
    return [radial_pair(n,alpha) for alpha in (1/16,1/2)]


PAIRS=np.array([[*q,wt[0]] for q,wt in twin_laws(2)])


def order(z):
    return np.where((z[...,0,0]<0)[...,None,None],z[...,PERM],z)


def geom(w):
    a=w[...,:2]*SIG
    p=(w[...,6:8]-w[...,8:])*SIG
    AB=a*p
    S=AB.sum(-1,keepdims=True)
    lo=-w[...,2:4]*a/a[...,:1]
    hi=w[...,4:6]*a/a[...,1:]
    c=(lo*AB[...,:1]+hi*AB[...,1:])/S
    width=hi-lo
    lam=width*AB.prod(-1,keepdims=True)/S
    return a,p,AB,lo,hi,c,width,lam


def eligible(z):
    a,p,_,lo,hi,*_=geom(z[...,0,:])
    return ((a>0)&(p>0)&(lo<SIG)&(hi>SIG)).all(-1)


def reset(z,rail=False):
    out=z.copy()
    w=out[...,0,:]
    a,p,AB,lo,hi,c,*_=geom(w)
    if rail:
        out[...,1,:]=0
        c=SIG
    w[...,2:4]=-a[...,:1]*c/a
    w[...,4:6]= a[...,1:]*c/a
    return out


def specs(age):
    # I natural overlap, Z same choices but no overlap, C fixed metric tangent.
    spec={group+r:(LAWS.index(r),int(group=="C"),-1,-1) for group in "IZC" for r in LAWS}
    if age==8192:
        for recv,give in ("LS","SL"):
            other=list(spec).index("Z"+give)
            gauss=list(spec).index("ZN")
            for op,name in enumerate(("m","v","sham","same","gnorm","step","fixv","mv","fixed"),2):
                spec[name+recv]=(LAWS.index(recv),op,LAWS.index(give) if op in (2,3,4,5,9) else -1,
                                  gauss if op in (8,10) else other)
            for op,name in enumerate(("plus","minus","alt"),11):
                spec[name+recv]=(LAWS.index(recv),op,-1,list(spec).index("m"+recv))
        for recv,give in ("QN","NQ"):
            for op,name in enumerate(("m","v","sham","same"),2):
                spec[name+recv]=(LAWS.index(recv),op,LAWS.index(give),-1)
    for kind in "IZ":
        for j,name in enumerate(TWINS):
            spec[kind+name]=(5+j,0,-1,-1)
    for j,name in enumerate(TWINS):
        spec["m"+name]=(5+j,2,6-j,-1)
    return spec


def branches(z,age):
    arms=specs(age)
    start=np.stack([z if key[0]=="I" else reset(z,key[0]=="C") for key in arms])
    return np.array(list(arms.values()),np.int32),start


@cache
def compile_trial():
    return kernel(__file__,"advance",(INT,INT,INT,INT,I32,F64,F64,F64,F64,F64,F64),
                  "-march=native","-ffast-math","-fopenmp-simd")


def rate(t):
    t=np.asarray(t)
    return .04/np.sqrt(2)*np.minimum(1,t/16384)*np.maximum(.01,.01**(2*t/1048576))


def prefix(w,seed,taps=AGE):
    from az import tiny
    run=tiny._kernel()
    state=np.zeros((3,10))
    state[0]=w
    release=np.zeros((1,2),np.int32)
    rng=np.random.default_rng([seed,0])
    t=0
    states=[]
    for stop in taps:
        while t<stop:
            k=min(stop-t,256)
            data=rng.standard_normal((k,2,1024))
            run(t,k,1,data,state,np.empty((k,10)),release)
            t+=k
        states.append(state.copy())
    return np.stack(states)


def rays(seed,age):
    k=AGE.index(age)
    return np.random.default_rng([seed,1+k]),np.random.default_rng([seed,3+k])


def batches(rng,k):
    x,aux=(r.standard_normal((k,2,1024)) for r in rng)
    r2=x[:,0]**2+x[:,1]**2
    r=np.sqrt(r2)
    mean=r.mean(1,keepdims=True)
    rms2=r2.mean(1,keepdims=True)
    f=np.empty((k,5,1024))
    f[:,0]=1.
    f[:,1]=np.abs(aux[:,0])
    f[:,2]=np.sqrt(r2+aux[:,0]**2+aux[:,1]**2)
    f[:,3]=1.
    f[:,1:4]*=np.sqrt(rms2[:,None]/np.mean(f[:,1:4]**2,axis=-1,keepdims=True))
    q=np.where(r2<CUT[0],NODES[0],np.where(r2<CUT[1],NODES[1],NODES[2]))
    q-=q.mean(1,keepdims=True)
    f[:,4]=mean+q*np.sqrt((rms2-mean**2)/np.mean(q*q,axis=1,keepdims=True))
    f[:,1:]/=r[:,None]
    if not (f.min()>0 and np.isfinite(f.max())):
        raise ValueError("nonpositive multiplier")
    return x,f


def acquire(z,seed,age,taps=TAPS,check=False):
    advance=compile_trial()
    spec,start=branches(z,age)
    st=start.copy()
    diag=np.zeros((len(st),len(DIAG)))
    aux=np.zeros((len(st),4))
    rng=rays(seed,age)
    t=0
    records=[]
    track=[]
    meta=np.array([np.inf,0.,0.,0.,0.,0.])
    for stop in taps:
        while t<stop:
            k=min(stop-t,64-t%64)
            x,f=batches(rng,k)
            if check:
                r=f*np.sqrt(x[:,0]**2+x[:,1]**2)[:,None]
                meta[1:]=np.maximum(meta[1:],[
                    np.max(abs((r*r).mean(-1)-(r[:,0:1]**2).mean(-1))),
                    np.max(abs(r[:,4].mean(-1)-r[:,0].mean(-1))),
                    np.sum((x[:,0,None]*f<x[:,1,None]*f)!=(x[:,0,None]<x[:,1,None])),
                    np.max(abs(r[:,0]**2-(x[:,0]**2+x[:,1]**2))),
                    np.max(abs((x[:,0,None]*f)*x[:,1,None]-(x[:,1,None]*f)*x[:,0,None]))])
            meta[0]=min(meta[0],f.min())
            advance(age+t,age,k,len(st),spec,x,f,st,diag,aux,PAIRS)
            t+=k
            if t%64==0 and t>=256:
                track.append(geom(st[[5,9],0])[6])
        records.append(np.concatenate((st.reshape(len(st),-1),diag),axis=-1).copy())
    return np.array(records),meta,np.array(track)


def read_state(data):
    n=list(data.shape[:-1])
    return data[...,:30].reshape(*n,3,10)


def smoke():
    import torch
    torch.set_num_threads(1)
    from az.tiny import initial,train
    seed=2300000
    while True:
        w=initial(seed)
        pref=prefix(w,seed,taps=(32,*AGE))
        assert np.max(abs(pref[0,0]-train(w,[seed,0],32)[-1,0]))<1e-13
        pair=order(pref[1:])
        if eligible(pair).all():
            break
        seed+=1
    print("smoke",seed,geom(pair[:,0]))
    for z,age in zip(pair,AGE):
        data,meta,_=acquire(z,seed,age,(0,16,64),True)
        print("geometry check",meta)
        assert np.max(meta[1:])<1e-12
        print("checks",dict(zip(DIAG,data[-1,0,30:])))
        print("last widths",geom(read_state(data)[-1,:,0])[6][:,0])
        assert np.max(data[...,-6])<1e-12


if __name__=="__main__":
    smoke()
