"""Independent endpoint solver, terminal accounting, invariants, frozen replays."""
from itertools import combinations
from time import process_time
import sys

import numpy as np
from scipy.special import betaincinv, ndtr

from az.model import NAMES, W, load, noisy
from refine import (LEVEL, LAYOUT, coordinates, estimate, fourth, grid, locations, solve,
                    sweep, widths)


def endpoint(w, x, ijk, hi):
    """Explicitly subdivide each layer and re-evaluate the entire prefix at the new grid."""
    i,j,k = ijk
    e = np.array([x[k], x[j], x[i], hi])
    for t in range(k, 10):
        h = np.zeros((len(e), 16))
        for l in range(t+1):
            u = e[:, None] if l == k else x[l]
            z = h@w.Wh.T+u*w.Wi
            h = np.maximum(0., z)
        a,b = np.nonzero(z[:-1]*z[1:] < 0)
        frac = z[a,b]/(z[a,b]-z[a+1,b])
        e = np.unique(np.r_[e, e[a]+frac*np.diff(e)[a]])
    h = np.zeros((len(e), 16))
    for l in range(10):
        u = e[:, None] if l == k else x[l]
        h = np.maximum(0., h@w.Wh.T+u*w.Wi)
    y = h@w.Wo.T
    # A competing logit is linear on each piece. Keep its whole positive side.
    slope = np.diff(y, axis=0)/np.diff(e)[:, None]
    offsets = y[:-1]-e[:-1,None]*slope
    masses = []
    for q,start,end in ((j,x[k],x[j]),(k,x[j],x[i]),(i,x[i],hi)):
        m = slope-slope[:,q,None]
        b = offsets-offsets[:,q,None]
        cut = np.divide(-b,m,where=m!=0,out=np.zeros_like(m))
        left = np.maximum(np.maximum(e[:-1],start),np.where(m<0,cut,-np.inf).max(1))
        right = np.minimum(np.minimum(e[1:],end),np.where(m>0,cut,np.inf).min(1))
        impossible = (m==0) & ((b>0) | ((b==0) & (np.arange(10)<q)))
        keep = (right>left) & ~impossible.any(1)
        masses.append((ndtr(-left[keep])-ndtr(-right[keep])).sum()/(ndtr(-x[k])-ndtr(-hi)))
    return np.array(masses)


def terminal(w, x, ijk, hi):
    i,j,k = ijk
    assert k == 9
    c = w.Wh@np.maximum(0.,x[0]*w.Wi)
    work = dense = 17+16
    for v in x[1:k]:
        h = np.maximum(0.,c+v*w.Wi)
        work += 32+16*np.count_nonzero(h)
        dense += 272
        c = w.Wh@h
    u = x[k]
    active = np.count_nonzero(c+w.Wi*u>0)
    roots = -c/w.Wi
    roots = roots[(roots>u) & (roots<hi)]
    inv = np.triu(roots[:,None]>roots[None,:],1).sum()
    e = np.sort(np.r_[u,x[i],x[j],roots,hi])
    y = np.maximum(0., c+e[:,None]*w.Wi)@w.Wo.T
    nr = len(roots)
    shared = 33+14*nr+inv+30+27*(nr+3)+10*nr+26
    arcs = 0
    for q,start,end in ((j,u,x[j]),(k,x[j],x[i]),(i,x[i],hi)):
        prev = False
        for r in np.flatnonzero((e[:-1]>=start)&(e[:-1]<end)):
            gap = y[r:r+2]-y[r:r+2,q,None]
            bad = (gap>0) | ((gap==0)&(np.arange(10)<q))
            if np.any(bad[0]&bad[1]):
                prev = False
                continue
            shared += 6*bad.sum()
            lo = max([0.]+[gap[0,g]/(gap[0,g]-gap[1,g]) for g in np.where(bad[0])[0]])
            up = min([1.]+[gap[0,g]/(gap[0,g]-gap[1,g]) for g in np.where(bad[1])[0]])
            if lo<up and not (prev and lo==0):
                arcs += 1
            prev = lo<up and up==1
    shared += 25*arcs
    return work+shared+16+20*active,dense+shared+320,nr,nr+3,arcs


def geometry():
    maximum = 0.
    for n in (1,2,4,8,16,32,64,128,256):
        idx,u = coordinates(n,np.random.default_rng(LAYOUT))
        f = fourth(u[:,0])
        maximum = max(maximum, np.max(abs(f-betaincinv(7,4,u[:,0]))))
        for mask,step in ((idx[:,2]<6,4),(idx[:,2]>=6,2)):
            v = u[mask]
            for k in range(1,4):
                np.testing.assert_allclose((v**k).mean(0), 1/(k+1), atol=1e-13)
            visits = max(1,n//step)
            width = widths(visits)
            code = np.floor(v*width)@np.r_[1,width.cumprod()[:-1]]
            cells = int(width.prod())
            blocks = code.reshape(-1,cells,len(v)//visits)
            np.testing.assert_equal(np.sort(blocks,axis=1),np.broadcast_to(np.arange(cells)[None,:,None],blocks.shape))
        pos = idx@np.array([100,10,1])
        mass = np.bincount(pos,weights=np.where(idx[:,2]>5,1.,2.))
        if n>=4:
            assert (mass>0).sum()==240
            np.testing.assert_allclose(mass[mass>0],n/2)
        x,ix,w,sp,coef,hi = grid(n)
        np.testing.assert_equal(idx,ix)
        i,j,k = idx.T
        h = np.arange(len(k))
        s = np.sort(x,axis=1)
        np.testing.assert_equal(s[:,-1],x[h,i])
        np.testing.assert_equal(s[:,-2],x[h,j])
        np.testing.assert_equal(s[:,-3],x[h,k])
        np.testing.assert_equal(s[:,-4],x[h,k])
        assert np.all(np.diff(s[:,:7],axis=1)>0)
        cc = ndtr(-np.column_stack([x[h,k],x[h,j],x[h,i],np.full(len(idx),hi)]))
        np.testing.assert_allclose(-np.diff(cc,axis=1)/(cc[:,:1]-cc[:,-1:]),sp,atol=1e-13)
        prob = np.bincount(idx[:,[1,2,0]].ravel(),weights=(sp*coef).ravel(),minlength=10)
        np.testing.assert_allclose(prob,.1,atol=1e-13)
        assert 10*ndtr(-hi) <= (1+1e-12)/(LEVEL*n)
    for n in (1,2):
        early = locations(n)[-110:]
        early = early[early[:,2]<6]
        for i,j in combinations(range(6),2):
            assert sum(i in t and j in t for t in early)==2
    extra = np.r_[np.linspace(1.e-7,.9999999,30001),np.geomspace(1.e-15,.1,1000),1-np.geomspace(1.e-15,.1,1000)]
    maximum = max(maximum,np.max(abs(fourth(extra)-betaincinv(7,4,extra))))
    assert maximum<5e-14
    print("Cubic marginals, coarse cells, placements, spacings, answer masses and tail bounds OK. Max beta error",maximum)


def independent(ws, n=1, take=None):
    x,idx,_,sp,f,hi = grid(n)
    if take:
        sel = np.linspace(0,len(x)-1,take,dtype=int)
    else:
        sel = np.arange(len(x))
    total = 0
    diff = 0.
    charged = 0
    for w in ws:
        fast = sweep(w,x[sel],idx[sel],hi)
        slow = np.array([endpoint(w,x[t],idx[t],hi) for t in sel])
        diff = max(diff,np.max(abs(slow-fast[:,:3])))
        assert np.all(fast[:,:3]>=-1e-13) and np.all(fast[:,:3] <= sp[sel]+1e-11)
        total += len(slow)
        last = sel[idx[sel,2]==9]
        if len(last):
            counts = [terminal(w,x[t],idx[t],hi) for t in last]
            np.testing.assert_equal(counts,fast[idx[sel,2]==9,3:])
            charged += len(last)
        if take is None:
            np.testing.assert_allclose(np.sum(f*slow),estimate(w,n*LEVEL)[0],atol=5e-11,rtol=0)
    print("n",n,"endpoint lines",total,"max error",diff,"terminal counters exact",charged)
    assert diff < 2e-8


def trial():
    geometry()
    ws = [noisy(load(name),.002,1,2153300+b)[0] for b,name in enumerate(NAMES)]
    independent(ws)
    independent(ws,n=256,take=96)
    rng = np.random.default_rng(2153310)
    err = 0.
    tied = W(*(a*0 for a in ws[0]))
    for n in (1,3,4,7,8,16,33,256):
        np.testing.assert_allclose(estimate(tied,n*LEVEL)[0],.1,atol=1e-13)
        for w in ws:
            p = rng.permutation(16)
            d = np.geomspace(.125,8.,16)
            rotated = W(d*w.Wi[p],d[:,None]*w.Wh[p][:,p]/d,2*w.Wo[:,p]/d+rng.standard_normal(16))
            y,cost,detail = solve(w,n*LEVEL)
            assert 0 <= y <= 1 and detail[0]==detail[1] and cost<=n*LEVEL
            err = max(err,abs(y-estimate(rotated,n*LEVEL)[0]))
    p,cost,info = solve(ws[0],150000)
    assert 0<=p<=1 and cost==150000 and 0<info[0]<info[1]
    print("Zero network, non-dyadic levels, gauge max error",err,"intentional stop lines",info[:2])
    assert err < 1e-10


if __name__ == "__main__":
    trial()
    print("CPU",process_time())
