"""Additional physical matrix-pricing sensitivity. This deliberately changes the stopping rule."""
import sys
from functools import cache
from time import process_time, perf_counter_ns

import numpy as np
from controls import load_ticks, pin, timed_weights
from fast import h, CAPS, DIR, P, I, fn, all_points, pack, run
from study import weights


@cache
def kernel():
    return fn('strict','strict',P,P,P,I,P)


def truncate(q):
    # Pay each whole SIMD block as soon as its first lane enters the original prefix.
    cost=np.zeros(len(q.grid.x),int)
    for k in h.K:
        ix=np.flatnonzero(q.spec[:,1]==k)
        cost[ix[::16]]=16*(17+288*(k-1)+h.POINTS[k-2]*(288*(9-k)+204))
    total=q.setup+np.cumsum(cost)
    n=np.searchsorted(total,q.cap,side='right')
    assert 0<n<len(cost)
    cut=h.Query(h.Grid(*(v[:n] for v in q.grid)),q.cap,q.spec[:n],q.trial[:q.spec[:n,0].sum()])
    table=pack(cut)
    table.view('i')[2]=q.setup
    return table,int(total[n-1])


def layout(j,seed):
    a,b=h.layout(CAPS[j],seed)
    p=all_points(CAPS[j],seed)
    return truncate(a),pack(b),truncate(p),(a,b,p)


def solve(w,arm,late=None):
    p,paid=arm
    z=np.zeros((2,5))
    elapsed=kernel()(w.ctypes.data,p.ctypes.data,None if late is None else late.ctypes.data,paid,z.ctypes.data)
    if elapsed<0: raise ArithmeticError("empty cut, buffer or charge bound failure")
    return elapsed,z


def check(w,g):
    e,l,p,qs=g
    z=np.vstack([solve(w,e,l)[1],solve(w,p)[1][0]])
    a,b=map(pack,qs[:2])
    raw=(*run(w,a,b,audit=True)[2],run(w,pack(qs[2]),audit=True)[2][0])
    for j,(query,table,row) in enumerate(zip(qs,raw,z)):
        n=int(row[2])
        assert 0<n<len(table) and row[3]<=query.cap and row[1]==query.cap
        k=query.grid.idx[:,2]
        mass=query.grid.weight[:n]
        expected=np.average(1.-(1.-table[:n,0])*query.grid.tilt[:n],weights=mass)
        np.testing.assert_allclose(expected,row[0],atol=2e-12,rtol=0)
        if j==1:
            prefix=17+288*(np.arange(10)-1)
            cost=query.setup+np.sum(((np.bincount(k)+15)//16*16)*prefix)
            assert cost==row[4]
            remaining=row[3]-cost-np.sum(table[:n,2]-prefix[k[:n]])
            assert 0<=remaining<=table[n,2]-prefix[k[n]]
        else:
            per=17+288*(h.K-1)+h.POINTS*(288*(9-h.K)+204)
            for size in (n,n+1):
                count=np.bincount(k[:size],minlength=10)[2:]
                work=query.setup+((count+15)//16*16)@per
                assert (size==n and work==row[3]) or (size==n+1 and work>query.cap)
    return z


def clocks(quick):
    before=load_ticks()
    g=np.random.default_rng(5469400)
    ws=timed_weights(5469401)
    fixed=[layout(j,5462000) for j in range(4)]
    core=pin(before)
    t=np.empty((4,len(ws),1 if quick else 5,4))
    grids=[]
    for j,grid in enumerate(fixed):
        e,l,p,qs=grid
        print('charged independent cut',CAPS[j],check(ws[0],grid),flush=True)
        a,b=pack(qs[0]),pack(qs[2])
        for r in range(t.shape[2]):
            start=perf_counter_ns()
            truncate(qs[0]); truncate(qs[2])
            grids.append(perf_counter_ns()-start)
            for i in g.permutation(len(ws)):
                w=ws[i]
                for m in g.permutation(4):
                    t[j,i,r,m]=(lambda:run(w,a,l),lambda:solve(w,e,l),
                                lambda:run(w,b),lambda:solve(w,p))[m]()[0]
        print("us H strict-H P strict-P",np.median(np.median(t[j],1),0)/1000,flush=True)
    return fixed,t,core,grids


def study(quick):
    fixed,t,core,grids=clocks(quick)
    ws=weights()
    table=np.empty((len(ws),2,4,2,3,5))
    for i in range(1 if quick else len(ws)):
        for f in range(2):
            for j in range(4):
                g=fixed[j] if not f else layout(j,5463000+i)
                e,l,p,qs=g
                if i==0: check(ws[i,0],g)
                for s,w in enumerate(ws[i]):
                    z=table[i,f,j,s]
                    z[:2]=solve(w,e,l)[1]
                    z[2]=solve(w,p)[1][0]
                    assert 0<z[:2,3].sum()<=CAPS[j] and 0<z[2,3]<=CAPS[j]
        if (i+1)%128==0: print("through",i,"cpu",process_time(),flush=True)
    if quick: return
    print("mean E,L,P rows",table[...,2].mean((0,1,3)))
    paid=table[...,3].mean((0,1,3))/CAPS[:,None]
    print('actual H P fractions',np.c_[paid[:,:2].sum(1),paid[:,2]])
    np.savez_compressed(DIR/'strict.npz',table=table,core=core,t=t,grids=grids)


if __name__=='__main__':
    study('quick' in sys.argv)
