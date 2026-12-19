"""Fresh, independent reference halves. Run only after the forecast lock."""
from functools import cache
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr,ndtri

from az.native import kernel,INT,F64,I32
from common import CAPS,GROUPS,NS,ROOT,STREAM,dev,digest,read,sha,stack,weights,write
from direct import classify,fast,independent,state
from forecast import rays,role

BATCH=32768
HALF_RAYS=32
PANEL=(2**22,)*3+(2**20,)*18
codes=np.arange(1000)
TAGS=role(codes//100,codes//10%10,codes%10)


def rate(flat,n,seed):
    rng=STREAM(seed)
    out=np.empty((4,BATCH),np.int32)
    count=np.zeros((3,1000),np.int64)
    active=0
    for _ in range(n//BATCH):
        x=rng.standard_normal((10,BATCH))
        pred,label,tag,ops=classify(flat,x,out)
        count[0]+=np.bincount(tag,minlength=1000)
        count[1]+=np.bincount(tag[pred==label],minlength=1000)
        lower=(pred!=label)&(pred!=tag//100)&(pred!=tag%10)
        count[2]+=np.bincount(tag[lower],minlength=1000)
        active+=int(ops.sum())
    hist=np.array([np.bincount(TAGS.clip(0),weights=row,minlength=24) for row in count],np.int64)
    assert hist[0].sum()==n and count[:,TAGS<0].sum()==0
    return hist,active


def controls(flat,seed,reps=4):
    """Empirical iid prefixes, also stopped by realized nonzero-column work."""
    estimates=[]
    for rep in range(reps):
        rng=STREAM([*seed,rep])
        paid=272
        hits=[]
        costs=[]
        while paid<int(CAPS[-1]):
            p,y,_,c=classify(flat,rng.standard_normal((10,BATCH)))
            hits.append(p==y)
            costs.append(c)
            paid+=int(c.sum())
        h=np.concatenate(hits).cumsum()
        work=272+np.concatenate(costs).cumsum()
        end=np.searchsorted(work,CAPS,side="right")
        fixed=CAPS//2880
        assert fixed[-1]<=len(h)
        estimates.append([h[fixed-1],h[end-1],end,work[end-1]])
    return np.array(estimates)


def conditional(flat,seed):
    """Integrate D under the two exponential excess laws on frozen gap contexts."""
    f,_,p,q,_=rays(7200000)
    n=len(p)
    h=HALF_RAYS
    rng=STREAM(seed)
    x=np.repeat(f[:,:10],2*h,axis=0)
    s=(np.arange(h)[None,:]+rng.random((n,h)))/h
    row=np.arange(len(x))
    for slot,power in ((p,2/3),(q,1/3)):
        key=slot.repeat(h)
        x[row,key]=-ndtri(ndtr(-x[row,key])*(s**power).ravel())
    y,lab,_,_=classify(flat,np.ascontiguousarray(x.T))
    assert np.array_equal(lab,q.repeat(h))
    return (y==lab).reshape(n,h).sum(1).astype(np.uint8)


def observe(w,g,i,n,base=2240000):
    flat=w.flat()
    hist,active=zip(*(rate(flat,n//2,[base+1000,g,i,k]) for k in range(2)))
    sample=controls(flat,[base+2000,g,i])
    x=STREAM([base+3000,g,i]).standard_normal((10,BATCH))
    p,y,_,work=classify(flat,x)
    pilot=[work.mean(),work.std(),int(np.sum(p==y)),
           fast(flat.astype("f"),x.astype("f"),BATCH,state(STREAM([base+3001,g,i])))]
    cond=np.zeros((2,0),np.uint8)
    if GROUPS[g][1]==.002:
        cond=np.stack([conditional(flat,[base+4000,g,i,h]) for h in range(2)])
    return dict(model=sha(flat),hist=hist,active=active,sample=sample,pilot=pilot,conditional=cond)


@cache
def independent_kernel():
    return kernel(ROOT/"repeat.cpp","repeat",(INT,F64,F64,I32),"-march=native","-mprefer-vector-width=512")


def rerate(flat,n,seed):
    rng=STREAM(seed)
    hits=0
    out=np.zeros(BATCH,np.int32)
    fn=independent_kernel()
    for _ in range(n//BATCH):
        x=rng.standard_normal((10,BATCH))
        fn(BATCH,flat,x,out)
        hits+=int(out.sum())
    return hits


def repeat(chunk=None):
    steps=range(0,192,16) if chunk is None else range(chunk,chunk+48,16)
    for start in steps:
        assert 0<=start<192 and start%16==0
        rows=[]
        for i in range(start,start+16):
            w=weights(1,i)
            rows.append([rerate(w.flat(),2**22,[2248005,1,i,h]) for h in range(2)])
        write(ROOT/".cache"/f"repeat{start}.npz",hist=np.array(rows))
        print("rerate",start+16,process_time(),flush=True)
    if chunk is None or chunk==144:
        v=[read(ROOT/".cache"/f"repeat{j}.npz")["hist"] for j in range(0,192,16)]
        write(ROOT/"repeat.npz",hist=np.concatenate(v),n=2**23)


def check():
    w=dev()
    fn=independent_kernel()
    out=np.zeros(BATCH,np.int32)
    for i in range(6):
        x=STREAM([2258010,i]).standard_normal((10,BATCH))
        w=dev(i)
        fn(BATCH,w.flat(),x,out)
        z=classify(w.flat(),x)
        a=independent(w,x)
        np.testing.assert_array_equal(a,z)
        np.testing.assert_array_equal(a[0]==a[1],out)
        top=x.argsort(axis=0)[-3:]
        k=np.max(top,axis=0)
        np.testing.assert_array_equal(3*(k-2)+(k==top[1])+2*(k==top[2]),TAGS[a[2]])
    t=process_time()
    data=observe(w,1,0,2**22,base=2250000)
    print("Dev rate, controls and conditional",process_time()-t,digest(data))
    t=process_time()
    a=rerate(w.flat(),2**20,[2258011,0])
    expected=rate(w.flat(),2**20,[2258011,0])[0][1].sum()
    print("Dev 2^20 rerating and original",a,expected,process_time()-t)
    assert a==expected


def run(g):
    models=read(ROOT/f"pred{g:02}.npz")["model"]
    results=[]
    for i in range(NS[g]):
        w=weights(g,i)
        assert models[i]==sha(w.flat())
        results.append(observe(w,g,i,PANEL[g]))
        if i%16==15:
            print("reference",g,i+1,"CPU",round(process_time(),1),flush=True)
    data=stack(results)
    write(ROOT/f"obs{g:02}.npz",**data)
    print("observed",g,digest(data),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dev":
        check()
    elif sys.argv[1]=="repeat":
        repeat(int(sys.argv[2]) if len(sys.argv)>2 else None)
    else:
        for g in map(int,sys.argv[1:]):
            run(g)
