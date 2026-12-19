"""Independent reference and speed control. Normal variates come from NumPy PCG64."""
from functools import cache
from itertools import permutations

import numpy as np
from az.native import kernel, INT, F64, I32

BATCH=32768
FAMILIES=np.array(list(permutations(range(10),3)))
CODES=FAMILIES@np.array([100,10,1])


@cache
def native():
    return kernel(__file__,"iid",(INT,F64,F64,F64,F64,INT,I32,I32,I32),
                  "-march=native","-mprefer-vector-width=512","-fopenmp-simd")


def classify(w,x,tag=1):
    n=x.shape[1]
    assert x.shape==(10,n) and n%32==0
    assert tuple(v.shape for v in w)==((16,),(16,16),(10,16))
    answer=np.empty((3,n),np.int32)
    native()(n,*w,x,int(tag),*answer)
    return answer


def reference(w,n,seed):
    hist=np.zeros((2,1000),np.int64)
    rng=np.random.default_rng(seed)
    assert n%BATCH==0
    for _ in range(n//BATCH):
        x=rng.standard_normal((10,BATCH))
        p,q,tag=classify(w,x)
        hist[0]+=np.bincount(tag,minlength=1000)
        hist[1]+=np.bincount(tag[p==q],minlength=1000)
    assert hist[0,CODES].sum()==n
    return hist[:,CODES]


def draw(w,n,seed):
    rng=np.random.default_rng(seed)
    hits=[]
    for i in range(0,n,BATCH):
        m=min(n-i,BATCH)
        x=rng.standard_normal((10,32*((m+31)//32)))
        p,q,_=classify(w,x,0)
        hits.append(p[:m]==q[:m])
    return np.concatenate(hits)


def sparse(w,x):
    """Charge even fewer MACs by skipping inactive columns, h0, and collapsing h1 exactly."""
    h=np.maximum(0.,w.Wi[:,None]*x[0])
    cost=16*np.ones(x.shape[1],np.int64)
    for t in range(1,10):
        h=np.maximum(0.,w.Wh@h+w.Wi[:,None]*x[t])
        cost+=16+(16 if t<9 else 10)*np.count_nonzero(h,axis=0)
    return cost


def check():
    from az.model import NAMES,load,noisy,logits
    import torch
    from time import perf_counter,process_time
    x=np.random.default_rng(2150098).standard_normal((10,BATCH))
    r,s,t=x.argsort(0)[-3:]
    for b,name in enumerate(NAMES):
        w=noisy(load(name),.004,1,2150090+b)[0]
        p,q,tag=classify(w,x)
        np.testing.assert_equal(logits([w],torch.tensor(x.T)[None])[0].argmax(-1).numpy(),p)
        np.testing.assert_equal(tag,100*t+10*s+r)
        np.testing.assert_equal(q,s)
        np.testing.assert_equal(classify(w,x,tag=0)[:2], [p,q])
        np.testing.assert_equal(classify(w,x,tag=-1)[0],p)
        print(name,"sparse cost mean",sparse(w,x).mean())
    print("Predictions, second largest and order tags matched Torch and NumPy",BATCH*6)
    for i in range(2):
        start=perf_counter()
        cpu=process_time()
        h=reference(w,2**20,2150089)
        print("reference",h.sum(1),"wall/CPU",perf_counter()-start,process_time()-cpu)
        start=perf_counter()
        cpu=process_time()
        print("draw",draw(w,2**20,2150089).sum(),"wall/CPU",perf_counter()-start,process_time()-cpu)


if __name__=="__main__":
    check()
