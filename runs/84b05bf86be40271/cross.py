"""Cross each outer rule with each kernel at a fixed sweep endpoint."""
from time import process_time, perf_counter
import sys

import numpy as np
from scipy.special import ndtr

from az.model import NAMES, load, noisy
from refine import grid, sweep
from study import ROOT, old, panel


def compare(w,n,current,rng):
    x,idx,_,_,f,hi = grid(n) if current else (*old.rule(n),4.)
    u = x[np.arange(len(idx)),idx[:,2]]
    assert x.max() < hi
    bound = np.sum(f.max(1)*ndtr(-hi)/ndtr(-u))
    funcs = (lambda:old.integrate(w,x,idx,high=hi),lambda:sweep(w,x,idx,hi))
    t = np.empty((2,3))
    data = [None,None]
    for a in range(3):
        for h in rng.permutation(2):
            start = perf_counter()
            data[h] = funcs[h]()
            t[h,a] = perf_counter()-start
    p = np.array([np.sum(d[:,:3]*f) for d in data])
    c = np.array([d[:,3].sum() for d in data])
    nr = np.count_nonzero(data[0][:,5]!=data[1][:,5])
    assert abs(p[0]-p[1]) <= bound+1e-10
    return np.r_[bound,p,c,np.median(t,axis=1),nr]


def main(trial):
    rng = np.random.default_rng(2144400)
    probe = noisy(load("example"),.002,1,2155550)[0]
    compare(probe,1,True,rng)
    ws = [probe] if trial else [panel(g,b)[0] for g in range(3) for b in range(6)]
    rows = np.array([[[compare(w,n,c,rng) for n in (1,8,256)] for c in (False,True)] for w in ws])
    print("Crossed grids. n, bound, max discrepancy, mean line MACs old/new, ms old/new, median speedup, root-count disagreements.")
    for h,name in enumerate(("old","new")):
        for j,n in enumerate((1,8,256)):
            a = rows[:,h,j]
            c = a[:,3:5].mean(0)/(110*n)
            wall = a[:,5:7].mean(0)*1000
            print(name,n,a[0,0],np.max(abs(a[:,1]-a[:,2])),c.round(1),wall.round(4),
                  round(np.median(a[:,5]/a[:,6]),3),int(a[:,7].sum()))
    if not trial:
        np.savez_compressed(ROOT/"cross.npz",comparison=rows)
    print("Cross CPU",process_time())


if __name__=="__main__":
    main("trial" in sys.argv)
