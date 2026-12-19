"""Post hoc direct timing at fixed larger workloads, with the frozen forecasts."""
from functools import cache
from time import process_time
import sys

import numpy as np
import torch

from controls import lattice_grid, qmc
from extension import COUNT
from iid import classify, draw
from score import bootstrap, bounds, fmt, show, totals
from study import CAPS, COPIES, K, LEVELS, NREF, ROOT, SIGMA, estimate, grid, load, noisy, panel, read
from timing import REPS, call


@cache
def normals(k):
    z = np.random.default_rng([2144800,k]).standard_normal((10,32*((k+31)//32)))
    return z,z.argsort(0)[-2,:k]


def reuse(w,k):
    z,q = normals(k)
    return (classify(w,z,-1)[0,:k]==q).mean()


def benchmark(trial):
    torch.set_num_threads(1)
    rng = np.random.default_rng(2144801)
    probe = noisy(load("example"),.004,1,2155860)[0]
    estimate(probe,CAPS[0])
    draw(probe,640,2144803)
    for n,k in zip(LEVELS,K):
        grid(n)
        lattice_grid(4*n)
        normals(int(k)*4)
    ws = [probe] if trial else [w for g in range(3) for b in range(6) for w in panel(g,b)[:2]]
    times = np.empty((len(ws),9,4,REPS,2))
    for j,w in enumerate(ws):
        for h,(n,k,c) in enumerate(zip(LEVELS,K,CAPS)):
            funcs = (lambda:estimate(w,c), lambda:draw(w,int(2*k),[2144802,j,h,r]).mean(),
                     lambda:reuse(w,int(4*k)),lambda:qmc(w,4*n))
            for r in range(REPS):
                for m in rng.permutation(4):
                    times[j,h,m,r] = call(funcs[m],max(1,8//n))
    if trial:
        print("Dev ms",np.median(times[0,:,:,:,0],axis=2)*1000)
    else:
        np.savez_compressed(ROOT/"wall.npz",timing=times)


def report():
    times = read(ROOT/"wall.npz")["timing"]
    print("POST HOC 30-model warm wall ms, same design as timing.py. New, iid 2k fresh, 4k reused, lattice 4× cap.")
    print("Median of three, mean across models. Then p10/50/90 wall relative to new for each control.")
    med = np.median(times[:,:,:,:,0],axis=-1)
    for h,n in enumerate(LEVELS):
        ratio = med[:,h,1:]/med[:,h,:1]
        print(n,fmt(med[:,h].mean(0)*1000,4),fmt(np.quantile(ratio,[.1,.5,.9],axis=0).T.ravel()))
    p,o,ext = [read(ROOT/f"{k}.npz") for k in ("forecast","observed","extension")]
    ids = np.arange(12*COPIES).reshape(12,COPIES)[:,:COUNT].ravel()
    np.testing.assert_equal(ext["model"][:-6],p["model"][ids])
    lat = np.column_stack([p["forecast"][ids,2:,2,0],ext["both"][:-6,:2,4]])
    new = p["forecast"][ids,:,0,0]
    r,v,_,_ = totals(o["hist"][ids])
    rng = np.random.default_rng(2144804)
    print("First 12 per base, 20k paired resamples. Ratios vs iid at original k. Exact, lattice 4×, difference, exact vs fresh 2k and reused 4k.")
    print("Larger workloads are wall sensitivities only. Times are unequal. Comparisons use the analytic iid risk.")
    for g in range(2):
        terms = []
        for b in range(6):
            start = (g*6+b)*COUNT
            s = slice(start,start+COUNT)
            q = np.stack([new[s],lat[s]],axis=-1)
            y = (q-r[s,None,None])**2-v[s,None,None]/NREF
            terms.append(bootstrap(rng,dict(y=y,v=v[s,None]/K),COUNT))
        ratio = np.mean([a["y"] for a in terms],0)/np.mean([a["v"] for a in terms],0)[:,:,None]
        ci = bounds(ratio)
        diff = bounds(ratio[:,:,0]-ratio[:,:,1])
        print("sigma",SIGMA[g])
        for h,n in enumerate(LEVELS):
            print(n,show(ci[:,h,0]),show(ci[:,h,1]),show(diff[:,h]),show(2*ci[:,h,0]),show(4*ci[:,h,0]))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        benchmark(sys.argv[1]=="trial")
    print("CPU",process_time())
