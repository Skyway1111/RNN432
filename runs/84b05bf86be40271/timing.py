"""Warm serial wall and process times, cold geometry, compiler cost and cached-input sensitivity."""
from functools import cache
from time import perf_counter, process_time
import sys

import numpy as np
import torch

from controls import lattice, lattice_grid, point_grid, points, qmc
from iid import classify, draw
from study import CAPS, K, LEVELS, ROOT, estimate, grid, load, noisy, old, panel

METHODS = ("exact","old","iid","reuse","lattice","stagger")
REPS = 3


@cache
def normals(n):
    x = np.random.default_rng([2144250,n]).standard_normal((10,32*((n+31)//32)))
    return x,x.argsort(0)[-2,:n]


def reused(w,n):
    z,q = normals(n)
    return np.mean(classify(w,z,-1)[0,:n]==q)


def call(fn, count=1):
    wall,cpu = perf_counter(),process_time()
    for _ in range(count):
        fn()
    return np.array([perf_counter()-wall,process_time()-cpu])/count


def pilot():
    w = noisy(load("example"),.002,1,2153690)[0]
    print("First call incl compile wall+CPU excluding compiler child",[
        call(fn).round(5).tolist() for fn in (
            lambda:estimate(w,CAPS[0]),lambda:old.estimate(w,CAPS[0]),lambda:draw(w,312,2153691))])


def setup():
    grid.cache_clear()
    old.rule.cache_clear()
    point_grid.cache_clear()
    lattice_grid.cache_clear()
    lattice._cdf_t.cache_clear()
    lattice.latin_families.cache_clear()
    lattice.inputs.cache_clear()
    lattice.latin_inputs.cache_clear()
    times,storage = [],[]
    for n,k in zip(LEVELS,K):
        funcs = [lambda:grid(n),lambda:old.rule(n),lambda:normals(int(k)),lambda:lattice_grid(n),
                 lambda:point_grid(n,"stagger")]
        times.append([call(f) for f in funcs])
        storage.append(sum(x.nbytes for x in grid(n)))
    return np.array(times),np.array(storage)


def benchmark(trial):
    torch.set_num_threads(1)
    pilot()
    cold,storage = setup()
    print("cold geometry ms [new,old,reuse,lattice,stagger incremental] and stored bytes exact")
    print(cold[:,:,0]*1e3)
    print(storage)
    if trial:
        models = [noisy(load("example"),.004,1,2153692)[0]]
    else:
        models = [w for g in range(3) for b in range(6) for w in panel(g,b)[:2]]
    rng = np.random.default_rng(2144251)
    timing = np.empty((len(models),9,len(METHODS),REPS,2))
    for j,w in enumerate(models):
        for a,(n,k,c) in enumerate(zip(LEVELS,K,CAPS)):
            m = int(k)
            funcs = [lambda:estimate(w,c), lambda:old.estimate(w,c),
                     lambda:draw(w,m,[2144252,j,a]),lambda:reused(w,m),
                     lambda:qmc(w,n),lambda:points(w,n,"stagger")]
            for r in range(REPS):
                for h in rng.permutation(len(METHODS)):
                    timing[j,a,h,r] = call(funcs[h],max(1,8//n))
        if j%6==5:
            print("timed",j+1,"CPU",round(process_time(),2),flush=True)
    print("warm ms",METHODS)
    print((1000*np.median(timing[:,:,:,:,0],axis=-1).mean(0)).round(4))
    if not trial:
        np.savez_compressed(ROOT/"timing.npz",cold=cold,storage=storage,timing=timing)
    print("timing CPU",process_time())


if __name__=="__main__":
    benchmark("trial" in sys.argv)
