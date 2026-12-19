"""Warm and one-off native timings with interleaved SIMD iid and measured-count rechecks."""
import ctypes as ct
from functools import cache
import os
import sys
import time
import numpy as np
from common import CAPS, I, P, NSTART, OUT, STREAM, digest, fn, group, load, save, speed
import flow
import line

ARM=('line','flow','line_cold','flow_cold','fresh64','fresh32','bank64','bank32')
RATE=(.8,1.,1.25)
CORE=3


class Job(ct.Structure):
    _fields_=[('p',P*14),('k',I*7)]


timed=fn('timer','timed',[P,I,I,P],ct.c_int64)


def rows(n):
    return np.maximum(16,16*np.ceil(np.asarray(n)/16).astype(int))


@cache
def inputs(k):
    cap=int(CAPS[k])
    grid=line.geometry(k)
    m=flow.multiplicity(cap)
    f,r=flow.geometry(m)
    return grid,f,line.schedule(k),r


def setup(k,w,w32,state,bank):
    cap=int(CAPS[k])
    vals=inputs(k)
    lib=[ct.cast(f,P) for f in (line.engine(False),flow.engine(False),line.builder(),flow.constructor(),speed)]
    ptrs=[v.ctypes.data for v in (w,w32,*vals,state,*bank)]
    return Job((P*14)(*lib,*ptrs),(I*7)(cap,line.MULT[k],flow.multiplicity(cap),
                                      int(k>=4),line.SEED,flow.SEED,flow.PRIMARY))


def counts(t,n):
    # arm,precision. Round the paid competing workload up for every individual model.
    t=np.asarray(t)
    n=np.asarray(n)
    return rows(np.median(t[...,:4,None]*n[...,None,:]/t[...,None,4:6],axis=-3))


def measure(g,dev=False,verify=False):
    pred=load(OUT/f'pred{g}.npz')['pred']
    n=len(pred)
    W=group(g,dev)[:n]; W32=W.astype('f')
    root=2340700 if dev else 2356000
    root+=10*int(verify)
    rng=STREAM([root,g])
    state=STREAM([root+1,g]).bit_generator.random_raw((4,8))
    bank=()
    if verify:
        before=load(OUT/f'time{g}.npz')['matched']
        assert before.shape==(n,9,4,2)
        x=STREAM([root+2,g]).standard_normal((10,320000))
        bank=(x,x.astype('f'))
    else:
        bank=(np.empty(0),np.empty(0,'f'))
    y=ct.c_double()
    price=np.zeros((n,9,3,2),int)
    times=np.zeros((n,9,3,8),np.int64)
    second=np.zeros((n,9,3,2,2),np.int64)
    # Warm both libraries and all fixed grids before the measured calls.
    for k in range(9):
        job=setup(k,W[0],W32[0],state,bank)
        for arm in range(8 if verify else 6):
            timed(ct.byref(job),arm,2048,ct.byref(y))
    t0=time.process_time()
    order=rng.permutation(n*9)
    for j,x in enumerate(order):
        i,k=divmod(int(x),9)
        job=setup(k,W[i],W32[i],state,bank)
        for r in range(3):
            if verify:
                price[i,k,r]=before[i,k,0]
            else:
                price[i,k,r]=rows((CAPS[k]//2880)*RATE[r]*np.array([1.,2.]))
            for arm in rng.permutation(12 if verify else 6):
                if arm>=8:
                    m,h=divmod(int(arm)-8,2)
                    b=4+h
                    count=int(before[i,k,1+2*m,h])
                else:
                    b=int(arm)
                    count=int(price[i,k,r,b%2])
                    if b>=6:
                        count=min(count,320000)
                v=timed(ct.byref(job),b,count,ct.byref(y))
                if arm>=8:
                    second[i,k,r,m,h]=v
                else:
                    times[i,k,r,b]=v
                if b<4:
                    assert abs(y.value-pred[i,k,b%2,0])<1e-7,(i,k,b,y.value,pred[i,k,b%2,0])
        if (j+1)%384==0:
            print('timing',g,'recheck',verify,j+1,round(time.process_time()-t0,2),flush=True)
    matched=counts(times,price)
    if verify:
        for m in (0,1):
            matched[:,:,1+2*m]=rows(np.median(times[:,:,:,1+2*m,None]
                 *before[:,:,None,1+2*m]/second[:,:,:,m],axis=2))
    assert np.all((times[...,:6]>0)&(times[...,:6]<10**10))
    return dict(times=times,price=price,second=second,matched=matched)


if __name__=='__main__':
    os.sched_setaffinity(0,{CORE})
    dev=sys.argv[1]=='dev'
    verify=sys.argv[1]=='verify'
    for g in ([1] if dev else map(int,sys.argv[2:])):
        for mode in ([False,True] if dev else [verify]):
            a=measure(g,dev,mode)
            save(OUT/f'{"checktime" if mode else "time"}{g}.npz',**a)
            print('timing',g,mode,digest(**a),flush=True)
            if dev:
                print('median us',np.round(np.median(a['times'],(0,2))/1e3,1))
                print('paid',np.median(a['matched'][:,:,0],0))
