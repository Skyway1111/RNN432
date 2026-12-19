"""Non-mechanistic controls. Classify every node. Preserve prefix reuse and active counts."""
import ctypes as ct
from functools import cache
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

import refine
from common import LEVEL, STREAM, dev
from direct import classify, fast, lib, state, I, P

lib.finite_nodes.argtypes=[P,P,I,I,I,P]
lib.finite_nodes.restype=ct.c_double
S = state(STREAM(2245000))  # unused by precomputed banks


@cache
def outer(n):
    """Stagger within each known label interval, with the frozen #1675 degree and layout."""
    x, idx, _, size, weight, hi = refine.grid(n)
    rng = STREAM([2144000,n])  # published assignment, not an experimental stream
    blocks = []
    dense = sparse = refine.SETUP+refine.LINE*len(x)
    for k in range(2,10):
        ix = np.flatnonzero(idx[:,2] == k)
        count = len(ix)
        if not count:
            continue
        m = 5 if k>=8 else 2
        ranks = np.array([rng.permutation(count) for _ in range(3*m)]).T.reshape(count,3,m)
        frac = (np.arange(m)+(ranks+.5)/count)/m
        span = size[ix,:,None]
        v = np.cumsum(span,axis=1)-span*(1-frac)
        tail = ndtr(-x[ix,k,None,None])
        nodes = -ndtri(tail-v*(tail-ndtr(-hi)))
        coef = weight[ix]*size[ix]/m
        z = np.column_stack([x[ix], idx[ix][:,[1,2,0]], coef, nodes.reshape(count,-1)])
        z = np.ascontiguousarray(np.pad(z.T,((0,0),(0,-count%8))))
        blocks.append((k,3*m,count,z))
        dense += count*(27+272*(k-1)+3*m*(206+272*(9-k)))
        sparse += count*(27+16*(k-1)+3*m*(46+16*(9-k)))
    return blocks, dense, sparse


def stagger(flat,n,audit=True):
    value = 0.
    blocks, dense, sparse = outer(n)
    for k,m,count,z in blocks:
        cost = np.empty(z.shape[1],np.int32) if audit else None
        value += lib.finite_nodes(flat.ctypes.data,z.ctypes.data,z.shape[1],k,m,
                                  None if cost is None else cost.ctypes.data)
        if audit:
            sparse += int(cost[:count].sum())
    assert 0<=value<=1+1e-10 and 0<sparse<=dense<=n*LEVEL
    return value,dense,sparse


@cache
def lattice_module():
    import torch
    torch.set_num_threads(1)
    from az.estimators import lattice
    return lattice


@cache
def inputs(cap,kind):
    """Keep published lattice; also test a denser lattice and unstructured Sobol normals."""
    if kind=="sobol":
        power = int((cap-272)//2488).bit_length()-1
        design = qmc.Sobol(10,scramble=True,rng=STREAM(2245001)).random_base2(power)
        x = ndtri(design)
        work = len(x)*2488+272
    else:
        lattice = lattice_module()
        extra, per = (0,3000) if kind=="lattice" else (272,2488)
        budget = cap-extra
        if budget//per < 720:
            X,y=lattice.latin_inputs(budget//per//90)
        else:
            X,y=lattice.inputs(*lattice.strata(budget,per))
        x=X.numpy()
        work=extra+len(x)*per
    assert work<=cap
    z=np.pad(x.T,((0,0),(0,-len(x)%16)),mode="constant")
    return np.ascontiguousarray(z),len(x),work


def points(flat,cap,kind="lattice",audit=True):
    x,n,work = inputs(cap,kind)
    if audit:
        z=classify(flat,x)
        y=np.count_nonzero(z[0,:n]==z[1,:n])
        sparse=int(z[3,:n].sum())+120*n+272
    else:
        y=fast(flat,x,x.shape[1],S)  # zero padding gives label 1 and prediction 0
        sparse=0
    return y/n,work,sparse


def clear_lattice():
    mod=lattice_module()
    for f in (inputs,mod.latin_inputs,mod.inputs,mod.latin_families,mod._cdf_t):
        f.cache_clear()


def verify():
    lattice=lattice_module()
    for i,n in enumerate([1,2,4,8,64,256]):
        w=dev(i)
        flat=w.flat()
        est,work,sc=stagger(flat,n)
        assert abs(est-stagger(flat,n,False)[0])<1e-13
        if n<=8:
            direct=0.
            cost=outer(n)[2]
            for k,m,c,z in outer(n)[0]:
                a=np.repeat(z[:10],m,axis=1)
                a[k]=z[16:].T.ravel()
                h=np.zeros((16,a.shape[1]))
                for t,v in enumerate(a):
                    h=np.maximum(0.,w.Wh@h+w.Wi[:,None]*v)
                    if t:
                        on=np.count_nonzero(h[:,:c*m:(m if t<k else 1)])
                        cost+=(16 if t<9 else 10)*on
                pred=(w.Wo@h).argmax(0).reshape(-1,3,m//3)
                yy=np.repeat(z[10:13].T[:,:,None],m//3,axis=2)
                np.testing.assert_array_equal(yy[:c],a[:,:c*m].argsort(0)[-2].reshape(c,3,-1))
                direct += float(np.sum((pred==yy)*z[13:16].T[:,:,None]))
            assert abs(direct-est)<1e-12 and cost==sc,(direct,est,cost,sc)
        cap=n*LEVEL
        p,c,_=points(flat,cap)
        assert lattice.estimate(w,cap)==(p,c)
        for method in ("lattice","denseq","sobol"):
            assert points(flat,cap,method,False)[:2]==points(flat,cap,method)[:2]
        print("dev level",n,"stagger dense,sparse",work,sc,"lattice MAC",c)
    print("prefix reuse, sparse accounting and lattice matched, CPU",process_time())


if __name__=="__main__":
    verify()
