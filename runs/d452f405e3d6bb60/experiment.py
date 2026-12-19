"""Training and local interventions. All branches use the same independent Gaussian suffix."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from az import tiny
from az.native import F64, I32, INT, kernel
from experiments.tiny_feedback import design

HERE=Path(__file__).resolve().parent
TMP=HERE/'.cache'
CUT,WARM,LATE,BATCH,BLOCK=1536,16384,32768,1024,512
GRID=np.array([1536,1600,1792,2048,2560,3072,4096,5632,6656,8192,10240,12288,14336,16384,
               18432,20480,24576,28672,32768])
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['OPENBLAS_NUM_THREADS']=='1'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def paired(fn,items):
    items=iter(items)
    with ThreadPoolExecutor(1) as pool:
        for x in items:
            y=next(items,None)
            if y is None:
                yield fn(x)
                break
            future=pool.submit(fn,y)
            yield fn(x)
            yield future.result()


def load(name):
    return dict(np.load(name))


def row(z,i):
    return {k:v[i] for k,v in z.items()}


def stack(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def rng(seed,stage):
    return np.random.default_rng([int(seed),stage])


def seeds_dev(n):
    z=load(TMP/'old.npz')
    for i in np.flatnonzero(z['T'])[:n]:
        a=z['arm'][i]
        yield dict(seed=z['seed'][i],j=1-z['k'][i],p=z['p'][i],
                   state=z['duo'][i,a],tail=z['tail'][i,a],rng=z['rng'][i])


def suffix(item,stage):
    r=rng(item['seed'],stage)
    if 'rng' in item and stage==1:
        r.bit_generator.state=json.loads(str(item['rng']))
    return r


@cache
def build():
    tiny._kernel()
    return kernel(HERE/'transfer.cpp','transfer',
                  (ct.c_void_p,INT,INT,INT,INT,INT,I32,F64,F64,F64,F64),
                  '-march=native','-ffast-math','-fopenmp-simd')


ROUTES='none Q X A q0 a0 qfix afix qflip alog log qlog x0 lit'.split()
CONTROLS='both other m v len'.split()
SWAPS='keep d v dv sham rev init'.split()


def arm(fast=1,mode='none',stop=WARM,lo=CUT,control='both',swap='keep',when=0,site=0,on=0,off=0):
    return [fast,ROUTES.index(mode),lo,stop,CONTROLS.index(control),SWAPS.index(swap),when,site,on,off]


def setup(item,arms):
    j=int(item['j'])
    configs=np.array(list(arms.values()),np.int32)
    assert len(arms)<=96
    state=np.tile(item['state'],(len(configs),1,1))
    d=state[0,0,8+j]-state[0,0,6+j]
    full=state[0,2,8+j]
    recent=item['tail'][8+j]
    assert 0<=recent<=full
    fast=configs[:,0]==1
    state[fast,2,6+j]=state[fast,2,8+j]=recent
    logs=np.zeros((len(arms),16))
    logs[:,0]=logs[:,2]=d
    logs[:,1]=np.where(fast,full,recent)
    return configs,state,logs


def prefix(job):
    """The tail uses the real 64 pre-update weights and independent zero initial v."""
    seed,start,branch,p=job
    r=rng(seed,0)
    train=tiny._kernel()
    s=np.zeros((2,3,10))
    s[:,0]=start
    rel=np.full((2,2),CUT*branch,np.int32)
    buf=np.empty((BLOCK,2,10))
    for t in range(0,CUT-64,BLOCK):
        n=min(CUT-64-t,BLOCK)
        train(t,n,1,r.standard_normal((n,2,BATCH)),s,buf,rel)
    for t in range(CUT-64,CUT):
        s[1,:2]=s[0,:2]
        train(t,1,2,r.standard_normal((2,BATCH)),s,buf,rel)
    k=int(np.argmax(abs(s[0,0,:2])))
    p=int(p or np.sign(s[0,0,k]))
    from choices import support
    side=support(s[0,0])
    weak=p*s[0,0,1-k]
    eligible=0<weak<.25 and p*s[0,0,k]>0 and side==p
    assert np.isfinite(s).all() and np.all(s[0,2]>=s[1,2])
    return dict(seed=seed,start=start,branch=branch,p=p,j=1-k,state=s[0].copy(),tail=s[1,2].copy(),
                side=side,eligible=eligible)


def select(n,ordinary=False):
    rows=[]
    start,end=(1828000,1828000+n) if ordinary else (1820000,1828000)
    tiny._kernel()
    for low in range(start,end,256):
        seeds=range(low,min(end,low+256))
        w=np.stack([tiny.initial(s) for s in seeds])
        if ordinary:
            jobs=[(s,x,0,0) for s,x in zip(seeds,w)]
        else:
            sides,unit=design(w)
            jobs=[]
            for seed,x,p,j in zip(seeds,w,sides,unit):
                if j<0: continue
                arm=int(p[0]==0)
                assert p[1-arm]==0 and abs(p[arm])==1
                jobs.append((seed,x,arm,int(p[arm])))
        rows.extend(paired(prefix,jobs))
        count=len(rows) if ordinary else sum(r['eligible'] for r in rows)
        print('screen',seeds[-1],'prefixes',len(rows),'selected',count,flush=True)
        if count>=n: break
    z=stack(rows)
    print('screen digest',digest(*z.values()))
    return z


def take(screen,n):
    chosen=np.flatnonzero(screen['eligible'])[:n]
    return {k:x[chosen] for k,x in screen.items()}
