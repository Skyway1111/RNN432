"""Blockwise acquisition. A complete pre-batch seal is required before observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
from engine import CACHE, prefix
from experiment import predict, stream
from observe import observe

SPLITS={'primary':(1536,0,1024),'late':(4096,1100,256),'dev':(1536,1200,12)}
BLOCK=32


def digest(d):
    h=hashlib.sha256()
    for k in sorted(d):
        if k not in ('timers','timing','prefix_time'):
            v=np.ascontiguousarray(d[k])
            h.update(f'{k}{v.dtype}{v.shape}\n'.encode())
            h.update(v)
    return h.hexdigest()


def splitkey(name,phase,j):
    return CACHE/f'{name}-{phase}-{j:04d}.npz'


def starts(name):
    _,first,n=SPLITS[name]
    return range(first,first+n,BLOCK)


def block(name,phase,j):
    with np.load(splitkey(name,phase,j)) as f:
        return {k:f[k] for k in f.files}


def rows(d):
    return [{k:v[i] for k,v in d.items()} for i in range(len(d['idx']))]


def gather(data):
    return {k:np.stack([d[k] for d in data]) for k in data[0]}


def seal(name,phase):
    h=hashlib.sha256()
    for j in starts(name):
        h.update(digest(block(name,phase,j)).encode())
    return h.hexdigest()


def acquire(name,phase,begin,end):
    t,first,n=SPLITS[name]
    dev=name=='dev'
    print(name,phase,'age',t,'n',n,'offset',first,'dev',dev,flush=True)
    if phase=='forecast':
        from az.zoo import flat, initialize
    else:
        print('Forecast seal',seal(name,'forecast'),flush=True)
    def job(row):
        i=int(row['idx'])
        if phase=='forecast':
            t0=time.thread_time()
            s=prefix(row['init'],stream(2222000,i,t,dev=dev),t)
            dt=time.thread_time()-t0
            return dict(idx=i,prefix_time=dt,**predict(s,i,t,dev))
        return dict(idx=i,**observe(row,i,t,dev))
    start=time.process_time();wall=time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for j in starts(name):
            if not begin<=j<end:
                continue
            if phase=='forecast':
                jobs=[dict(idx=i,init=flat(initialize((2230000 if dev else 2220000)+i,(4,3))))
                      for i in range(j,min(j+BLOCK,first+n))]
            else:
                jobs=rows(block(name,'forecast',j))
            d=gather(list(pool.map(job,jobs)))
            assert all(np.isfinite(v).all() for v in d.values())
            np.savez(splitkey(name,phase,j),**d)
            print(j,len(jobs),digest(d),f'CPU {time.process_time()-start:.3f} wall {time.monotonic()-wall:.3f}',flush=True)
    if all(splitkey(name,phase,j).exists() for j in starts(name)):
        print(name,phase,'seal',seal(name,phase),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name',choices=SPLITS)
    cli.add_argument('phase',choices=['forecast','observe'])
    cli.add_argument('--begin',type=int,default=0)
    cli.add_argument('--end',type=int,default=9999)
    acquire(**vars(cli.parse_args()))
