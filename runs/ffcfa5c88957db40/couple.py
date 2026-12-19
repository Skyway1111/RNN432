"""Forward test changing only the joint training law of two readout entries."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np

from engine import CACHE,C,D,I,library,draw,evolve,schedule,pairs
from run import digest,gather,rows
from select_pair import AGE,N,H,REPS,coins,rng

CODE=np.array([[2,-2],[2,2],[1,1],[1,-1]],np.int8)
LABELS='H L N S'.split()
MASKS=np.stack([-CODE,CODE])
TIMES=(0,32,256)
_isolate=library('couple','-ffast-math','-fopenmp-simd','-mprefer-vector-width=512').isolate
_isolate.argtypes=(I,I,I,D,D,C,D)
_isolate.restype=None


def branch(state,sites,mask,x):
    s=np.array(np.broadcast_to(state,(2,4,3,32)),order='C')
    _isolate(len(x),*map(int,sites),s,x,np.ascontiguousarray(mask),schedule(AGE,len(x)))
    assert np.isfinite(s).all()
    return s


def measurements(w,j,pair):
    a,b=pair
    z=w[:,:,20+j::4]
    gap=z[:,:,a]-z[:,:,b]
    win=z.argmax(-1)
    raw=pairs(*w).sum(-3)
    selected=raw[:,2+j]
    changed=(win[0]==a)&(win[1]==b) | (win[0]==b)&(win[1]==a)
    return np.stack([*gap,*win,changed,selected[:,a,b]+selected[:,b,a],
                     (raw[:,:,a,b]+raw[:,:,b,a]).sum(1),
                     (raw[:,:,b,a]-raw[:,:,a,b]).sum(1)],-1)


def replicate(row,r,audit=False):
    i,sel,dev=int(row['idx']),int(row['selector']),bool(row['dev'])
    orientation=coins(i,sel,r,dev)
    mask=MASKS[:,:,None,:]*orientation[:,None]
    x=draw(rng(i,sel,r,1,dev),N,3)
    state=row['state']
    s=branch(state,row['sites'],mask,x)
    if audit:
        test=branch(state,row['sites'],mask[:,:,:1],x[:1])
        check=np.stack([evolve(state,AGE,x[:1,k:k+1].copy()) for k in range(3)])
        keep=np.ones(32,bool)
        keep[row['sites']]=False
        np.testing.assert_array_equal(test[...,keep],np.broadcast_to(check[0][:,keep],test[...,keep].shape))
        for j in row['sites']:
            match=np.sort(check[1:,:,j],axis=0)[:,None,:]
            np.testing.assert_array_equal(np.sort(test[...,j],axis=0),np.broadcast_to(match,(2,4,3)))
    tail=rng(i,sel,r,2,dev)
    out=[]
    prev=0
    for t in TIMES:
        if t>prev:
            s=evolve(s,AGE+N+prev,draw(tail,t-prev))
        out.append(measurements(s[:,:,0],int(row['column']),row['pair']))
        prev=t
    return np.stack(out)


def trial(row,reps=REPS):
    return np.stack([replicate(row,r,not r) for r in range(reps)])


def load(name,phase):
    with np.load(CACHE/f'{name}-column-{phase}.npz') as f:
        return {k:f[k] for k in f.files}


def acquire(name,size=None):
    pred=load(name,'forecast')
    print('selector seal',digest(pred))
    group=rows(pred)[:size]
    t=time.process_time()
    w=time.monotonic()
    out=[]
    with ThreadPoolExecutor(2) as pool:
        for j,row in enumerate(pool.map(trial,group)):
            out.append(row)
            if j%8==7 or j==len(group)-1:
                print('completed',j+1,'CPU',round(time.process_time()-t,3),
                      'wall',round(time.monotonic()-w,3),flush=True)
    out=dict(observed=np.stack(out))
    print('column outcome seal',digest(out))
    np.savez(CACHE/f'{name}-column-outcome.npz',**out)


if __name__=='__main__':
    acquire(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
