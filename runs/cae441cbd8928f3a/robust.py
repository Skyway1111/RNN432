"""Hold selected courses fixed and change only tie handling and the target."""
import sys
import numpy as np

from az.tiny import unpack
from experiments.tiny_sectors import measure
from common import H, ORDERS, ROOT, SPAN, pool, process_time, run, score, start
from catalog import catalog, sets
from design import FIRST

TARGETS=(.9,.95)


def alternative(trace):
    w=trace[:,:10].copy()
    a,d=w[:,:2],w[:,8:]-w[:,6:8]
    r=w[:,2:6].reshape(-1,2,2)
    e=64*np.finfo(float).eps*np.maximum(1,abs(w).max(1))**3
    err=score(w)[:,1]
    # With no zero read coefficient or slope cancellation, only double silence ties.
    bad=(abs(a)<=e[:,None]).any(1)|(abs(d)<=e[:,None]).any(1)|(abs((a*d).sum(1))<=e)
    err[bad]=10
    full=trace[:,10]
    strict=full.copy()
    flip=full.copy()
    for s in (-1,1):
        c=(r@np.maximum(0,s*a)[...,None])[...,0]
        gate=np.arctan(-c/a)
        lo=np.where(a<0,gate,-np.pi/2).max(1)
        hi=np.where(a>0,gate,np.pi/2).min(1)
        zero=np.maximum(0,hi-np.maximum(lo,s*np.pi/4))/(2*np.pi)
        one=np.maximum(0,np.minimum(hi,s*np.pi/4)-lo)/(2*np.pi)
        strict-=zero
        flip+=one-zero
        err+=(4*e[:,None]/np.maximum(abs(c),abs(a))).sum(1)
    w[:,:2]*=-1
    w[:,6:8],w[:,8:]=w[:,8:].copy(),w[:,6:8].copy()
    check=score(w)
    assert (abs(check[:,0]-flip)<=err+check[:,1]).all()
    y=np.stack([full,flip,strict],axis=-1)
    margin=abs(y[:,None,:]-np.array(TARGETS)[:,None]).min((1,2))-err
    uncertain=np.flatnonzero(margin<=0)
    for t in uncertain:
        mass,acc,mirror=measure(unpack(trace[t,:10]))
        y[t]=[acc,mirror,(acc+mirror-mass[1])/2]
        margin[t]=abs(y[t]-np.array(TARGETS)[:,None]).min()-1.e-10
        assert margin[t]>0
    passed=y[:,None,:]>=np.array(TARGETS)[:,None]
    count=np.cumsum(passed,axis=0,dtype=np.int16)
    count[SPAN:]-=count[:-SPAN].copy()
    done=count==SPAN
    times=np.where(done.any(0),done.argmax(0),H+1)
    return times,margin.min(),len(uncertain)


def assess(pilot=False):
    t0=process_time()
    design=np.load(ROOT/'tmp'/f'design{FIRST}.npz')['picks'][:,0,:2]
    true=np.load(ROOT/'tmp'/f'proof{FIRST}_{H}.npz')['counts'][:,:,1]
    matched=np.load(ROOT/'tmp'/'matched5593000-truth.npz')['times']
    raw={}
    margins=[]
    for case,n in (('forecast',len(design)),('matched',len(matched))):
        pairs=[]
        for i in range(1 if pilot else n):
            if case=='forecast':
                w,x=start(FIRST+i),pool(FIRST+i)
                routes=ORDERS[design[i]][:,None]
                ref=true[i,design[i],None]
            else:
                w,x=start(5593000+i),catalog(5593000+i,12,False)
                means=matched[i].mean(1)
                pick=[means.argmin(),means.argmax()]
                idx=ORDERS[:16] if pilot else ORDERS
                routes=sets('matched')[pick][:,idx]
                ref=matched[i,pick,:len(idx)]
            checks=[]
            for path in routes.reshape(-1,6):
                trace=run(w,x,np.ascontiguousarray(path[None]),trace=True)[3]
                times,margin,count=alternative(trace)
                checks.append(times)
                margins.append([margin,count])
            checks=np.array(checks,np.int16).reshape(2,-1,2,3)
            np.testing.assert_array_equal(ref,checks[:,:,0,0])
            pairs.append(checks)
            if case=='matched' or i+1==n:
                print(case,i+1,'CPU',round(process_time()-t0,3),flush=True)
        raw[case]=np.array(pairs)
    print('min slack',np.min(margins,0)[0],'fallback',np.sum(margins,0)[1],flush=True)
    if not pilot:
        np.savez_compressed(ROOT/'tmp'/'robust.npz',**raw,margin=margins)


if __name__=='__main__':
    assess('pilot' in sys.argv)
