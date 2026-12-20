"""Price actual setup, lookup, stock and conditionally integrated alternatives."""
from time import process_time_ns
from functools import cache
import sys
import numpy as np
from design import D, TMP, INT, F64, FLAGS, kernel, pulse, inputs, drives, variants, threshold, digest, METHODS
from blind import locked

# point queries, including the cheaper dense direct kernel, with shared final drives
IDS=(-2,-1,0,1,2,3,5,6,7,8,9,10,11,12,13)
NAMES=('dense','stock')+tuple(METHODS[i] for i in IDS[2:])
RATE=(0,1,5,6,9,10,11,12,13)


@cache
def function():
    return kernel(D/'price.cpp','bench',(INT,INT,INT,INT,INT,F64,F64,F64,F64,F64),
                  *FLAGS,'-fopenmp-simd','-mprefer-vector-width=512')


def call(w,d,x,idx,op,det=None,*,save=None,repeats=1):
    n=len(d)
    if det is None: det=int(pulse(w)[0])
    if save is None: save=np.empty(1)
    k=x.shape[1] if op in (0,3) else 1
    z=np.empty((n,k))
    fn=function()
    times=[]
    for _ in range(repeats):
        t=process_time_ns()
        fn(n,idx,op,k,det,w,d,x,z,save)
        times.append((process_time_ns()-t)/n)
    return z,np.median(times)


def before(w,j,x):
    task=variants(w,j)
    d=drives(w,x)[1]
    edits=threshold(w,d)[0]
    v=[]
    for i,t in enumerate(task):
        b=edits[i-2] if i in (2,3) else d if i==0 else drives(t,x)[1]
        v.append(call(t,b,x,0,1)[0][:,0])
    for method in RATE[1:]:
        v.append(call(w,d,x,method,1)[0][:,0])
    y=np.array(v)
    assert np.isfinite(y).all() and y.min()>=0 and y.max()<1.0000001
    return y


def measure(w,j,n=2048,repeats=7):
    g=np.random.default_rng([5646101,j])
    seq=g.normal(size=(n,10))
    d=drives(w,seq)[1]
    det=int(pulse(w)[0])
    shared=[g.normal(size=(n,k)) for k in (1,8,64)]
    saved=np.empty((n,144))
    out=[]
    for i in IDS:
        def time(op,x,idx=i):
            return call(w,d,x,idx,op,det,save=saved,repeats=repeats)
        if i>=0:
            count=time(4,seq)[0].mean()
            setup=time(2,seq)[1]
            query=time(3,shared[0])[1]
        else: count=setup=query=0.
        full=[time(0,x) for x in shared]
        if i==-2: exact=[a for a,_ in full]
        if i==-1:
            for (a,_),ref in zip(full,exact): np.testing.assert_array_equal(a,ref)
        if i>=0:
            for (a,_),x in zip(full,shared):
                np.testing.assert_array_equal(a,call(w,d,x,i,3,det,save=saved)[0])
        rate=time(1,seq)[1] if i!=-2 else np.nan
        out.append([count,setup,query,*(t for _,t in full),rate])
    return np.array(out)


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        from validate import intervals
        g=np.random.default_rng(5649106)
        w=g.normal(size=432)*.21
        x=g.normal(size=(1024,10))
        d=drives(w,x)[1]
        r=before(w,998,x)
        truth=intervals(w,x,d,9)
        for f,z in [(r[0],truth[:,4]),(call(w,d,x,-1,1)[0][:,0],truth[:,3])]:
            np.testing.assert_allclose(f,z,atol=1.e-11,rtol=0)
        print('two integrals vs full-mask intersection max residual',
              abs(r[0]-truth[:,4]).max(),abs(call(w,d,x,-1,1)[0][:,0]-truth[:,3]).max())
        print('timing smoke',measure(w,998,n=256,repeats=2).shape)
    elif sys.argv[1]=='before':
        for j in range(int(sys.argv[2]),int(sys.argv[3])):
            w=np.load(TMP/f'w{j}.npy')[1].astype(float)
            a=np.array([before(w,j,inputs(j,65536,p)) for p in range(2)])
            np.save(TMP/f'rates{j}.npy',a)
            print(j,digest((a,)))
    else:
        jobs,weights,_=locked()
        timing=[]
        for (j,age),w in zip(jobs,weights):
            if age==65536 and j<8:
                timing.append(measure(w,j))
                print('price',j)
        np.save(TMP/'timing.npy',timing)
        print('rows',NAMES)
        print(np.round(np.median(timing,axis=0),3))
