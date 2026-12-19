"""One-model wrappers, alternative SIMD kernels and cached point competitors."""
from time import perf_counter_ns,process_time
import os
import sys
import numpy as np

from common import CAPS,OUT,STREAM,group,load,oldiid,save,speed,unpack
from controls import clear_lattice,point
from forecast import MAIN,bank
from timing import CORE,rows
import flow
import line
import refine


EXTERNAL=('line','flow','refined','strata','lattice','lattice2','lattice4','fresh64')
SIMD=('k1','k4','k8','k16','parent')


def sample(w,s,n):
    speed(w.ctypes.data,None,int(n),s.ctypes.data,int(w.dtype==np.float32),8)


def challenge(dev=False):
    rng=STREAM(2340830 if dev else 2356300)
    state=rng.bit_generator.random_raw((4,8))
    nmodel=2 if dev else 24
    idx=rng.permutation(192)[:nmodel]
    w=group(1,True)
    out=np.empty((nmodel,9,2,len(SIMD)),np.int64)
    hits=np.empty(1,np.int32)
    jobs=np.array(list(np.ndindex(out.shape)))
    rng.shuffle(jobs)
    fw=w.astype('f')
    for h,k,b,j in jobs:
        v=(fw if b else w)[idx[h]]
        n=int(rows((CAPS[k]//2880)*(1+b)))
        if j==4:
            addr=w[idx[h]].ctypes.data
            seed=(2346000 if dev else 2356400)+int(18*h+2*k+b)
            start=perf_counter_ns()
            oldiid(addr,1,n,None,seed,32 if b else 64,1,None,hits.ctypes.data)
        else:
            addr=v.ctypes.data
            block=(1,4,8,16)[j]
            start=perf_counter_ns()
            speed(addr,None,n,state.ctypes.data,int(b),block)
        out[h,k,b,j]=perf_counter_ns()-start
    return out


def model(w,flat,name,k,construct):
    cap=int(CAPS[k])
    if name=='line':
        return line.estimate(w,cap)[0]
    if name=='flow':
        return flow.estimate(w,cap)[0]
    if name=='refined':
        return refine.estimate(w,cap)[0]
    return point(flat,bank(name,k) if construct else PREP,False)


def clear(name):
    if name in ('line','strata'):
        line.geometry.cache_clear()
    elif name=='flow':
        flow.geometry.cache_clear()
    elif name=='refined':
        refine.grid.cache_clear()
    else:
        clear_lattice()


def compare(dev=False):
    global PREP
    root=2340831 if dev else 2356301
    rng=STREAM(root)
    state=STREAM(root+1).bit_generator.random_raw((4,8))
    first=process_time()
    count=2 if dev else 24
    idx=rng.permutation(8 if dev else 192)[:count]
    groups=np.ones(count,dtype=int) if dev else np.tile([1,2],count//2)
    times=np.empty((count,9,len(EXTERNAL),2),np.int64)
    pred={g:load(OUT/f'pred{g}.npz')['pred'] for g in set(groups)}
    weights={g:group(g,dev) for g in set(groups)}
    w0=weights[1][0]
    for name in EXTERNAL[:-1]:
        model(unpack(w0),w0,name,0,True)
    sample(w0,state,1024)
    for h,(i,g) in enumerate(zip(idx,groups)):
        v=weights[g][i]
        w=unpack(v)
        for k in rng.permutation(9):
            k=int(k)
            for j in rng.permutation(len(EXTERNAL)):
                name=EXTERNAL[j]
                if name=='fresh64':
                    n=rows(CAPS[k]//2880)
                    for cold in (1,0):
                        t=perf_counter_ns()
                        sample(v,state,n)
                        times[h,k,j,cold]=perf_counter_ns()-t
                    continue
                clear(name)
                t=perf_counter_ns()
                q=model(w,v,name,k,True)
                times[h,k,j,1]=perf_counter_ns()-t
                if j>=3:
                    PREP=bank(name,k)
                t=perf_counter_ns()
                y=model(w,v,name,k,False)
                times[h,k,j,0]=perf_counter_ns()-t
                p=pred[g][i,k,MAIN.index(name),0]
                assert abs(q-p)<1e-8 and abs(y-p)<1e-8,(h,k,j,q,y,p)
                PREP=None
        print('comparison',h+1,round(process_time()-first,2),flush=True)
    return dict(times=times,index=idx,groups=groups,simd=challenge(dev))


if __name__=='__main__':
    os.sched_setaffinity(0,{CORE})
    dev='dev' in sys.argv
    a=compare(dev)
    save(OUT/'external.npz',**a)
