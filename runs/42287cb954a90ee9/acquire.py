"""Prefix and paired post-cut training. Use locked doses only for the four explicit bias arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import time

import numpy as np

from common import (AGE, ARMS, B, CACHE, CHECK, F64, HERE, NAMES, canon,
                    eligible, legendre, library)

z, w = legendre(48, 0., 48.)
QUAD = np.concatenate([z*z/2, 2*w*np.exp(-z)/(1+np.exp(-z))**2])


@lru_cache(None)
def native():
    f = library('train').run
    f.argtypes = [ct.c_int]*3+[F64]*9
    f.restype = None
    return f


def batch(seed, stage, steps):
    return np.random.default_rng([seed,stage]).standard_normal((steps,2,B))


def history(n, start):
    out = np.zeros((n,6))
    out[:,4:] = np.array([.9,.999])**start
    return out


def step(state, cfg, t, hist, X, aux=None, sums=None, schedule=None):
    if aux is None:
        if t >= AGE:
            raise ValueError("supply additional post-cut batches")
        aux = np.zeros(1)
    if sums is None:
        sums = np.zeros((len(cfg),24))
    if schedule is None:
        if np.any(cfg[:,0]>=16):
            raise ValueError("missing locked bias schedules")
        schedule=np.zeros((67,4,2))
    assert schedule.shape==(67,4,2)
    last = np.empty((len(cfg),2,10))
    native()(int(t),len(X),len(cfg),X,aux,QUAD,cfg,schedule,state,hist,sums,last)
    if not np.isfinite(state).all():
        raise FloatingPointError("nonfinite learning")
    return sums,last


def prefix(job):
    s, w0 = job
    out = np.zeros((1,3,10))
    out[0,0] = w0
    rng = np.random.default_rng([s,0])
    h = history(1,0)
    for t in range(0,AGE,512):
        step(out,np.array([ARMS['N']]),t,h,rng.standard_normal((512,2,B)))
    return out[0]


def post(job, names=NAMES):
    s, start, schedule = job
    cfg = np.array([ARMS[name] for name in names])
    rng,other = (np.random.default_rng([s,j]) for j in (1,2))
    states, sums, blocks = [], [], []
    h = history(len(cfg),AGE)
    out = np.repeat(start[None],len(cfg),axis=0)
    t = 0
    for end in CHECK:
        agg = np.zeros((len(cfg),24))
        while t<end:
            n = min(end-t,64 if t>=2048 else 512)
            part,_=step(out,cfg,AGE+t,h,rng.standard_normal((n,2,B)),other.standard_normal((n,2,B)),schedule=schedule)
            agg+=part
            if t>=2048:
                blocks.append(part[[names.index(a) for a in ('D','Db')],2:4]/n)
            t+=n
        states.append(out.copy())
        sums.append(agg)
    return np.array(states),np.array(sums),np.array(blocks)


def run(jobs, fn):
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=[]
        for i, row in enumerate(pool.map(fn,jobs)):
            results.append(row)
            if (i+1)%32==0 or i==0:
                print('done',i+1,'elapsed',round(time.perf_counter()-t,3),flush=True)
    return results


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lockcheck(folder):
    hashes = (folder/'seal.txt').read_text().splitlines()
    for line in hashes:
        expected, file = line.split()
        if digest(folder/file)!=expected:
            raise ValueError(file+' changed after sealing')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('prefix','post'))
    p.add_argument('--count', type=int, default=8)
    p.add_argument('--held', action='store_true')
    args = p.parse_args()
    folder = HERE if args.held else CACHE
    pre = folder/'cut.npz'
    future = folder/'future.npz'
    if args.stage=='prefix':
        from az.tiny import initial
        if args.held and pre.exists():
            raise FileExistsError(pre)
        seeds = np.arange(2260000,2260512) if args.held else np.arange(2279000,2279000+args.count)
        w = np.array([initial(int(s)) for s in seeds])
        state = np.array(run(zip(seeds,w),prefix))
        ok = eligible(canon(state[:,0]))
        np.savez_compressed(pre,seeds=seeds,initial=w,state=state,ok=ok)
        print('eligible',sum(ok),'of',len(ok),digest(pre))
    else:
        if args.held:
            lockcheck(folder)
            if future.exists():
                raise FileExistsError(future)
        with np.load(pre) as data:
            seeds, state, ok = (data[k] for k in ('seeds','state','ok'))
        with np.load(folder/'forecast.npz') as f:
            np.testing.assert_array_equal(f['seeds'],seeds[ok])
            schedule=f['bias']
        jobs = zip(seeds[ok],state[ok],schedule)
        states, sums, blocks = map(np.array,zip(*run(jobs,post)))
        np.savez_compressed(future,seeds=seeds[ok],arms=NAMES,check=CHECK,state=states,sums=sums,blocks=blocks)
        print('completed',len(states),future.name,digest(future))


if __name__=='__main__':
    main()
