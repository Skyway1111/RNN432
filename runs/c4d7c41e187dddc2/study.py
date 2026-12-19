"""Disintegrate the conditional law at the last arriving leader and the fourth-largest input."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
NETS = ("example", "s0", "s1", "s2", "s3", "s4")
SCALES = (.002, .004)
LIB = ct.CDLL(str(CACHE / "lib.so"))
P, I = ct.c_void_p, ct.c_int
for name, args in dict(project=[P,I,P,P,I,I,P,P,P], check_hinge=[I,P,P],
                       rank_only=[P,I,P,P,P,P], simulate=[P,I,P,P,P,P,P]).items():
    func = getattr(LIB, name)
    func.argtypes = args
    func.restype = None


def rng(*key):
    return np.random.Generator(np.random.PCG64(key))


def read_model(b):
    with np.load("data/models.npz") as f:
        return np.concatenate([f[f"{NETS[b]}.{block}"].ravel() for block in ("Wi","Wh","Wo")]).astype(float)


def ptr(a):
    if a is not None:
        assert a.flags.c_contiguous and a.dtype == np.float64
        return a.ctypes.data


def contexts(gen, n):
    x = gen.standard_normal((n, 10))
    top = np.argsort(-x, axis=1)[:, :4]
    k = top[:, :3].max(1)
    i, j = top[:, :3][top[:, :3] != k[:, None]].reshape(n, 2).T
    row = np.arange(n)
    return np.stack([i, j, k, x[row, i], x[row, j], x[row, top[:, 3]]], 1)


def edges(c):
    return np.column_stack([ndtr(-c[:, 5:2:-1]), np.zeros(len(c))])


def masses(c):
    p = edges(c)
    return (-np.diff(p) / p[:, :1])[:, None, :] / 7


def cond(p, c):
    return (p * masses(c)).sum((1, 2))


def cuts(c, bins, strategy="zero"):
    # Four independent laws. The first one is used for every non-fourth lower slot.
    knots = np.column_stack([np.full(len(c), -9.), c[:, 5:2:-1], np.full(len(c), 9.)])
    l, h = knots[:, :-1], knots[:, 1:]
    nodes = np.linspace(0, 1, bins + 1)
    def quant(a, b, u):
        left = ndtr(a)[...,None] * (1-u) + ndtr(b)[...,None] * u
        right = ndtr(-a)[...,None] * (1-u) + ndtr(-b)[...,None] * u
        return np.where(right < left, -ndtri(right), ndtri(left))
    z = quant(l, h, nodes)
    if strategy == "zero" and bins > 1:
        cross = (l < 0) & (h > 0)
        half = np.linspace(0, 1, bins//2 + 1)
        z[cross] = np.concatenate([quant(l[cross], np.zeros(cross.sum()), half)[:, :-1],
                                   quant(np.zeros(cross.sum()), h[cross], half)], 1)
    z[...,0], z[...,-1] = l, h
    assert (np.diff(z,axis=-1)>0).all()
    return np.ascontiguousarray(z)


def solve(w, c, variant, gates=True):
    n = len(c)
    p = np.empty((n, 7, 3))
    g = np.zeros((n, 160)) if gates or variant == "rank" else None
    cost = np.zeros((n, 4))
    if variant == "rank":
        LIB.rank_only(ptr(w), n, ptr(c), ptr(p), ptr(g), ptr(cost))
    else:
        bins = int(variant[-1])
        mode = {"u":0, "e":0, "l":1, "g":2, "p":10, "b":20, "s":60, "r":61}[variant[0]]
        z = cuts(c, bins, "equal" if variant[0]=="e" else "zero")
        LIB.project(ptr(w), n, ptr(c), ptr(z), bins, mode, ptr(p), ptr(g), ptr(cost))
    assert np.isfinite(p).all() and p.min()>=-1e-9 and p.max()<=1+1e-8, (variant,p.min(),p.max())
    if g is not None:
        assert np.isfinite(g).all() and g.min()>=-1e-8 and g.max()<=1+1e-8
    return p, g, cost


def free_slots(c):
    return np.nonzero(~(c[:, :3, None] == np.arange(10)).any(1))[1].reshape(len(c), 7)


def inputs(c, sizes, gen=None, sobol=None):
    # Independent coordinates in arrival order, excluding the three fixed slots.
    q = free_slots(c)
    k = c[:,2].astype(int)[:,None]
    index = (k - 2 - (q < k)).ravel()
    es = edges(c)
    rates = np.broadcast_to(sizes[:,None,:], (len(c),7,3)).ravel()
    stop = np.cumsum(rates)
    group = np.repeat(np.arange(len(rates),dtype=np.int32), rates)
    row = np.arange(len(group))
    if sobol is None:
        v = gen.random((len(group),7))
    else:
        offset = row - (stop-rates)[group]
        v = sobol[offset] + gen.random((len(rates),7))[group]
        v -= np.floor(v)
    pos = index[group//3]
    bands = group%3
    ctx = group//21
    upper = es[ctx,bands+1] + v[row,pos]*(es[ctx,bands]-es[ctx,bands+1])
    v *= ndtr(c[:,5])[ctx,None]
    v[row,pos] = upper
    np.maximum(v,1e-300,out=v)
    ndtri(v, out=v)
    v[row,pos] *= -1
    assert np.isfinite(v).all()
    return v


def sample(w, c, counts, gen, *, gates=True, sobol=None, return_x=False):
    counts = np.ascontiguousarray(np.broadcast_to(counts,(len(c),3)), dtype=np.int32)
    p = np.empty((len(c),7,3))
    g = np.zeros((len(c),160)) if gates else None
    x = inputs(c,counts,gen,sobol)
    assert len(x)==counts.sum()*7 and counts.min()>0
    LIB.simulate(ptr(w),len(c),ptr(c),ptr(x),counts.ctypes.data,ptr(p),ptr(g))
    return (p,g,x) if return_x else (p,g)


def independent(w,c,counts,x):
    # Explicitly reconstruct physical sequences. Label by sorting, never the band.
    q = free_slots(c)
    def one(ctx, slot, values):
        i,j,k,A,B,U = ctx
        seq = np.zeros((len(values),10))
        fixed = [int(i),int(j),int(slot)]
        seq[:,fixed] = [A,B,U]
        seq[:,np.delete(np.arange(10),fixed)] = values
        assert (np.argsort(-seq,axis=1)[:,3]==slot).all()
        assert (np.argsort(-seq,axis=1)[:,:3].max(1)==k).all()
        h = np.zeros((len(values),16))
        g = []
        for v in seq.T:
            h = np.maximum(0,h @ w[16:272].reshape(16,16).T + v[:,None]*w[:16])
            g.append((h>0).mean(0))
        z = h @ w[272:].reshape(10,16).T
        return (z.argmax(1)==np.argsort(seq,axis=1)[:,-2]).mean(), np.concatenate(g)
    p = np.zeros((len(c),7,3))
    g = np.zeros((len(c),160))
    at=0
    weights=masses(c)
    for i in range(len(c)):
        for j in range(7):
            for b in range(3):
                n=counts[i,b]
                p[i,j,b],active=one(c[i],q[i,j],x[at:at+n])
                g[i]+=weights[i,0,b]*active
                at+=n
    assert at==len(x)
    return p,g


def smoke():
    from scipy.integrate import quad_vec
    from scipy.stats import truncnorm
    gen = rng(5400001)
    # Independent 1D numerical integral over the true dominant variable and uniform residual.
    tests=[]
    for n in range(96):
        a,b=sorted(gen.uniform(-3,3,2))
        tests.append([a,b,*gen.normal(size=2),0. if n%3==0 else 10**gen.uniform(-4,1)])
    tests=np.array(tests + [[-9,.5,0,1,0],[-9,9,0,1,2],[-.1,.1,.3,0,.6],
                            [.1,.1001,-.1,1,.0001],[-2,.5,0,0,0]],float)
    pred=np.empty((len(tests),4))
    LIB.check_hinge(len(tests),ptr(tests),ptr(pred))
    actual=[]
    for lo,hi,a,b,r in tests:
        mu,sd=truncnorm.stats(lo,hi,moments='mv')
        sd=np.sqrt(sd)
        def f(x):
            y=a+b*x
            l=max(-r,min(r,-y))
            if not r:
                p,g,mean=float(y>0),float(y>0),max(0,y)
            else:
                p=(r-l)/(2*r)
                g=((r**3-l**3)/3+y*(r*r-l*l)/2)*1.5/r**3
                mean=p*(y+(l+r)/2)
            return np.array([p,mean,mean*(x-mu)/sd,g])*np.exp(-.5*x*x)
        roots=[(-a+r)/b,(-a-r)/b] if b else []
        num=quad_vec(f,lo,hi,points=roots,epsabs=1e-12,epsrel=1e-12)[0]
        actual.append(num/((ndtr(hi)-ndtr(lo))*np.sqrt(2*np.pi)))
    err=abs(pred-actual)
    print("hinge checks",len(pred),"max abs by p,mean,coefficient,residual slope",err.max(0))
    if err.max()>3e-7:
        i=np.unravel_index(err.argmax(),err.shape)[0]
        print("offender",tests[i],pred[i],actual[i])
        raise ArithmeticError("inconsistent projection")
    w=np.zeros(432)
    w[0]=1; w[16+16]=1; w[272+9*16:272+9*16+2]=[1,-2]
    c=np.array([[0,8,9,3.,1.,-.6]])
    exact=(ndtr(-2.)-ndtr(-3.))/(ndtr(-1.)-ndtr(-3.))
    print("single innovation shift-register expected",exact)
    for kind in ("rank","u1","u2","u4","u8"):
        p,g,cost=solve(w,c,kind)
        np.testing.assert_allclose(p,np.tile([0,exact,0],(1,7,1)),atol=5e-11)
        p,_,_=solve(np.zeros_like(w),c,kind)
        np.testing.assert_equal(p,np.tile([0,0,1],(1,7,1)))
    print("single innovation and exact tie checks passed")
    w=read_model(0)+.002*gen.standard_normal(432)
    c=contexts(gen,9)
    counts=gen.integers(3,49,(len(c),3),dtype=np.int32)
    p,g,x=sample(w,c,counts,gen,return_x=True)
    p2,g2=independent(w,c,counts,x)
    np.testing.assert_equal(p,p2)
    np.testing.assert_allclose(g,g2,rtol=0,atol=1e-14)
    print("np recurrence vs native",len(x),"decisions max abs",abs(p-p2).max(),abs(g-g2).max())
    for variant in ("rank","g1","u1","u2","u4","l4","u8","s2","s4","r4"):
        p,g,cost=solve(w,c,variant)
        a,r,o=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
        ix=gen.permutation(16)
        s=np.exp(gen.normal(size=16))
        v=np.r_[a[ix]*s,(r[ix][:,ix]*s[:,None]/s).ravel(),(o[:,ix]/s).ravel()]
        p2,g2,_=solve(v,c,variant)
        err=np.max(abs(p-p2))
        ge=np.max(abs(g.reshape(-1,16)[:,ix]-g2.reshape(-1,16)))
        print(variant,"rescale/permute",err,ge,"mean work",cost.mean(0))
        assert max(err,ge)<1e-7


def dev():
    for b in range(6):
        gen=rng(5400010+b)
        w=read_model(b)+.002*gen.standard_normal(432)
        c=contexts(gen,128)
        refs=[]
        for r in range(2):
            start=time.perf_counter()
            obs=[sample(w,cc,96,gen) for cc in np.array_split(c,4)]
            p,g=[np.concatenate(v) for v in zip(*obs)]
            refs.append((cond(p,c),p,g))
            print("dev truth",NETS[b],r,len(c)*21*96,time.perf_counter()-start)
        print("model variant: bias rmse branch_rmse gate_rmse meanops latency_us maxerror")
        for variant in ("rank","g1","l1","u1","l2","u2","e2","u4","e4","l4","u8","s2","s4","r4"):
            start=time.perf_counter()
            p,g,cost=solve(w,c,variant)
            elapsed=(time.perf_counter()-start)/len(c)*1e6
            y=cond(p,c)
            err=(y-refs[0][0])*(y-refs[1][0])
            fine=((p-refs[0][1])*(p-refs[1][1])*masses(c)).sum((1,2))
            gates=((g-refs[0][2])*(g-refs[1][2])).mean(1)
            print(NETS[b],variant,"%.6f %.6f %.6f %.6f %.0f %.1f %.6f"%(
                (y-.5*(refs[0][0]+refs[1][0])).mean(),
                *[np.sqrt(max(0,v.mean())) for v in (err,fine,gates)],
                cost[:,:3].sum(1).mean(),elapsed,abs(y-.5*(refs[0][0]+refs[1][0])).max()))


if __name__=="__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
