"""Finite point comparisons. These are never used to correct a prediction."""
import ctypes as ct
from functools import cache
import numpy as np
from scipy.special import ndtr, ndtri
from common import P, I, STREAM, classify, fn
from line import CAPS
from policy import axes

weighted=fn('points','weighted',[P,P,I],ct.c_double)
POINT=('strata','lattice','dense','sobol','lattice2','lattice4')


def affine_nodes(g,h,p,q,u):
    i=np.arange(len(h))
    x=g[h,:10].astype(float)
    z=(2*x[i,p]+x[i,q])/np.sqrt(5)
    t=(-ndtri(u*ndtr(-z))-z)/np.sqrt(5)
    x[i,p]+=2*t
    x[i,q]+=t
    return x


def pack(x,q,weight):
    z=np.ascontiguousarray(np.column_stack([x,q,np.broadcast_to(weight,len(q))]).T)
    return np.pad(z,((0,0),(0,-len(q)%8)))


def same(g,k):
    h,p,q,t=axes(g)
    cap=int(CAPS[k])
    n=(cap-272-850*len(g))//(2368+40)
    rng=STREAM([2352100,k])
    reps=np.full(len(q),n//len(q))
    reps[rng.permutation(len(q))[:n%len(q)]]+=1
    assert reps.min()>0
    j=np.repeat(np.arange(len(q)),reps)
    a=np.arange(n)-np.repeat(np.cumsum(reps)-reps,reps)
    u=np.empty(n)
    for b in range(reps.min(),reps.max()+1):
        for offset in range(b):
            ix=(reps[j]==b)&(a==offset)
            u[ix]=(offset+(rng.permutation(ix.sum())+.5)/ix.sum())/b
    x=affine_nodes(g,h[j],p[j],q[j],u)
    wt=g[h[j],27].astype(float)/g[:,27].sum(dtype=float)/2/reps[j]
    base=272+850*len(g)+40*n
    return pack(x,q[j],wt),n,base+2368*n,base


@cache
def lattice_module():
    import torch
    torch.set_num_threads(1)
    from az.estimators import lattice
    return lattice


def clear_lattice():
    a=lattice_module()
    for f in (a.latin_inputs,a.inputs,a.latin_families,a._cdf_t):
        f.cache_clear()


def regular(name,k):
    cap=int(CAPS[k])
    if name=='sobol':
        from scipy.stats import qmc
        power=((cap-272)//2488).bit_length()-1
        x=ndtri(qmc.Sobol(10,scramble=True,rng=STREAM([2352101,k])).random_base2(power))
        q=np.argsort(x,axis=1)[:,-2]
        work=272+len(q)*2488
    else:
        l=lattice_module()
        base,price=(272,2488) if name=='dense' else (0,3000)
        use=cap*{'lattice2':2,'lattice4':4}.get(name,1)-base
        X,Q=(l.latin_inputs(use//price//90) if use//price<720 else l.inputs(*l.strata(use,price)))
        x,q=X.numpy(),Q.numpy()
        work=base+len(q)*price
    return pack(x,q,1./len(q)),len(q),work,len(q)*120+272


def point(w,bank,cost=True):
    z,n,dense,base=bank
    if cost:
        pred,target,_,work=classify(w,z[:10])
        assert np.array_equal(target[:n],z[10,:n])
        return z[11]@(pred==target),dense,base+int(work[:n].sum())
    return weighted(w.ctypes.data,z.ctypes.data,z.shape[1])
