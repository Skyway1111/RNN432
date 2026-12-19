"""Outcome-selected diagnostics. Angular decisions at warmup and exact stream continuation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import pairwise
from math import atan, inf, pi
from pathlib import Path

import numpy as np

from az import tiny
from experiment import CHUNK, END, PREFIX, digest, stack
from experiments.tiny_sectors import inside
from forecast import sides
from pack import load
from report import summary

GRID = np.r_[np.arange(PREFIX, END+1, 128), 17408, 18432, 20480, 24576, 32768]


def angular(a, b):
    mass = np.zeros((3, 3, 2))
    for x in [-1,1]:
        models = []
        knots = {-inf, inf, x}
        for w in [a,b]:
            p,q,r,s,u,v,c,d,e,f = map(Fraction,w)
            m,n = max(p*x,0), max(q*x,0)
            lines = [(p,r*m+s*n,e-c),(q,u*m+v*n,f-d)]
            models.append(lines)
            knots.update(-h/t for t,h,k in lines if t)
        intervals = sorted(knots)
        for l,r in pairwise(intervals):
            y = inside(l,r)
            for lines in models:
                slope = sum(t*k for t,h,k in lines if t*y+h>0)
                bias = sum(h*k for t,h,k in lines if t*y+h>0)
                if slope and l < -bias/slope < r:
                    knots.add(-bias/slope)
        for l,r in pairwise(sorted(knots)):
            y = inside(l,r)
            indices = []
            for lines in models:
                z = sum(k*max(t*y+h,0) for t,h,k in lines)
                indices.append(1+(z>0)-(z<0))
            mass[indices[0], indices[1], int(y<x)] += (atan(r)-atan(l))/(2*pi)
    np.testing.assert_allclose(mass.sum((0,1)),.5,atol=2e-14,rtol=0)
    return mass


def cases(ref):
    event = ref["event"][:,1,0]
    change = ref["labels"][:,1,1:5] != ref["labels"][:,1,:1]
    G = ref["weak"][:,0]!=ref["weak"][:,1]
    return G,change,event


def contrast(ref):
    G,y,ev = cases(ref)
    use = G[:,None] & (ev[...,0]<=END)
    pairs = np.argwhere((G[:,None]&y) | use)
    z = ref["final"]
    m = np.stack([angular(z[i,1,0],z[i,1,j+1]) for i,j in pairs])
    f = ref["native"][:,1]
    for col,axis in [(0,2),(1,1)]:
        q = m.sum(axis)
        a = q[:,2,1]+q[:,:2,0].sum(1)
        pred = f[pairs[:,0],(pairs[:,1]+1)*col]
        np.testing.assert_allclose(np.c_[q[:,1].sum(1),a],pred[:,1:],atol=2e-14,rtol=0)
    M = m.sum(-1)
    for label, mask in [("Y",y),("W only",use & ~y)]:
        p = M[mask[tuple(pairs.T)]]
        disagree = p[:,2,:2].sum(1)+p[:,:2,2].sum(1)
        mirror = p[:,0,1:].sum(1)+p[:,1:,0].sum(1)
        strict = p[:,2,0]+p[:,0,2]
        relation = p.sum((1,2))-np.trace(p,axis1=1,axis2=2)
        print("G D",label,"n edits",len(p),"classification disagreement mean p10/50/90 >.1 >.25")
        for name, v in [("first index",disagree), ("last index",mirror),
                        ("different strict winners",strict), ("including tie↔strict",relation)]:
            print(name, f"{v.mean():.7g}",summary(v),(v>.1).sum(),(v>.25).sum())
    print("All joint angular marginals agree with standalone tie/accuracy",len(pairs))


def pick(ref, n, m):
    G,y,ev = cases(ref)
    sel = np.flatnonzero(G & y.any(1))[:n]
    other = np.flatnonzero(G & ~y.any(1) & ref["risk"][:,1])[:m]
    return np.r_[sel,other]


def extend(z, ref, ix):
    train = tiny._kernel()
    rel = np.zeros((5,2), np.int32)
    def one(i):
        rng = np.random.default_rng(0)
        rng.bit_generator.state = json.loads(z["rng"][i])
        family = z["family"][i,1].copy()
        path = np.empty((GRID[-1]-PREFIX+1,5,10))
        path[0] = family[:,0]
        for t in range(PREFIX,GRID[-1],CHUNK):
            data = rng.standard_normal((CHUNK,2,1024))
            train(t,CHUNK,5,data,family,path[t-PREFIX+1:t-PREFIX+1+CHUNK],rel)
        np.testing.assert_array_equal(path[END-PREFIX],ref["final"][i,1,:5])
        assert np.isfinite(path).all()
        k = ref["k"][i,1]
        change = np.sign(path[1:,:,:2]) != np.sign(path[:-1,:,:2])
        times = ref["event"][i,1,0,:,3]
        sign = np.sign(path[:,:,:2])
        for j, t in enumerate(times):
            diff = np.flatnonzero((sign[:END-PREFIX+1,0]!=sign[:END-PREFIX+1,j+1]).any(1))
            assert (PREFIX+diff[0] if len(diff) else END+1)==t
        return dict(side=sides(path[GRID-PREFIX]), end=path[-1].copy(),
                    flips=change[:END-PREFIX,0][:,[1-k,k]].sum(0))
    with ThreadPoolExecutor(2) as pool:
        extra = stack(list(pool.map(one,ix)))
    return dict(index=ix,grid=GRID,**extra)


def report(data, ref):
    G,y,ev = cases(ref)
    ix, grid, labels = data["index"],data["grid"],data["side"]
    np.testing.assert_array_equal(labels[:,-1],sides(data["end"]))
    h = np.searchsorted(grid,END)
    np.testing.assert_array_equal(labels[:,h],ref["labels"][ix,1,:5])
    different = labels[:,:,1:]!=labels[:,:,:1]
    Y = y[ix]
    selected = Y.any(1)
    print("\nPostselected G D warm-sensitive starts",selected.sum(),"and off-outcome risk controls",(~selected).sum())
    print("Unedited 8192→16384 input sign transitions j,k p10/50/90 selected vs control",
          *(summary(data["flips"][s,j]) for s in [selected,~selected] for j in range(2)))
    print("Selected with any j,k sign change", (data["flips"][selected]>0).sum(0))
    print("First observed support discrepancy on 128-step grid, Y paths",summary(grid[different.argmax(1)[Y]]))
    W = ev[ix,:,0][Y]
    print("W earlier / simultaneous / later",*((v).sum() for v in
          [W<grid[different.argmax(1)[Y]],W==grid[different.argmax(1)[Y]],W>grid[different.argmax(1)[Y]]]))
    print("step; selected seeds with any discrepancy, same edited paths still differing,",
          "exact ordered pair retained, control seeds with any discrepancy")
    for t in np.r_[np.arange(11776,END,512),grid[h:]]:
        j = np.searchsorted(grid,t)
        same = labels[:,j]==labels[:,h]
        print(t,different[selected,j].any(1).sum(),(different[:,j]&Y).sum(),(same[:,:1]&same[:,1:]&Y).sum(),
              different[~selected,j].any(1).sum())
    both = (labels[:,-1,:1]==0) & (labels[:,-1,1:]==0)
    print("Among Y paths both members bilateral by last checkpoint", (both & Y).sum(), "of",Y.sum())
    print("Follow-up SHA256",digest(*data.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("low",type=int)
    p.add_argument("high",type=int)
    p.add_argument("--sizes",type=int,nargs=2,default=[96,32])
    args = p.parse_args()
    ref = dict(np.load(args.evidence))
    ids = pick(ref,*args.sizes)[args.low:args.high]
    block = extend(load(args.source), ref, ids)
    print("Follow-up",len(ids),digest(*block.values()))
    np.savez_compressed(args.output,**block)
