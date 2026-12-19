"""Exploratory test beyond the budgets used to choose the layout. Same models and future references."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
import torch

from az.model import load,noisy
from controls import lattice_grid,qmc
from study import (ROOT, COPIES, LEVEL, NAMES, NREF, NCLEAN, digest, model_id, old,
                   panel, read, solve, grid)

COUNT = 12
DEPTHS = (512,1024,2048)
CAPS = LEVEL*np.array(DEPTHS)


def predict(w):
    rows = []
    for n in DEPTHS:
        a,c,info = solve(w,n*LEVEL)
        v,d,legacy = old.solve(w,n*LEVEL)
        b,e = qmc(w,n)
        rows.append([a,c,v,d,b,e,info[0]==info[1],legacy[0]==legacy[1]])
    return rows


def forecast(trial):
    torch.set_num_threads(1)
    for n in DEPTHS:
        grid(n)
        old.rule(n)
        lattice_grid(n)
    t = process_time()
    ws = [noisy(load("s2"),.004,1,2155150)[0]] if trial else [
        w for g in range(3) for b in range(6) for w in panel(g,b)[:COUNT]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = []
        for r in pool.map(predict,ws):
            rows.append(r)
            if len(rows)%24==0:
                print("extension",len(rows),"CPU",process_time(),flush=True)
    a = np.array(rows)
    data = dict(model=np.array([model_id(w) for w in ws]),both=a)
    print("n=512,1024,2048",len(ws),"avg CPU",round((process_time()-t)/len(ws),3))
    assert np.isfinite(a).all()
    print("Stops",(a[:,:,6:]!=1).sum(0),"max ratio",np.max(a[:,:,[1,3,5]]/CAPS[:,None],axis=0))
    if trial:
        print(a)
    else:
        np.savez_compressed(ROOT/"extension.npz",**data)
        print("Extension digest",digest(data))


def report():
    from score import bounds,bootstrap,fmt,show,totals
    d = read(ROOT/"extension.npz")
    o = read(ROOT/"observed.npz")
    ids = np.arange(12*COPIES).reshape(12,COPIES)[:,:COUNT].ravel()
    ids = np.r_[ids,np.arange(12*COPIES,12*COPIES+6)]
    np.testing.assert_equal(d["model"],o["model"][ids])
    q,v,half,nref = totals(o["hist"][ids])
    f = d["both"][:,:,:6:2]
    c = d["both"][:,:,1:6:2]
    print("Extended panel",digest(d),"count",COUNT,"stops",(d["both"][:,:,6:]!=1).sum((0,1)))
    print("Mean charges new old QMC",c.mean(0))
    print("Depths",DEPTHS,"new, old, lattice, paired resamples 20000 seed 2144500.")
    rng = np.random.default_rng(2144500)
    k = CAPS//2880
    for g in range(2):
        sl = slice(g*6*COUNT,(g+1)*6*COUNT)
        e = f[sl]-q[sl,None,None]
        a = v[sl,None,None]
        z = dict(loss=e**2-a/NREF,baseline=a/k[:,None],spent=a/(c[sl]//2880))
        reps = []
        for b,name in enumerate(NAMES):
            ix = slice(b*COUNT,(b+1)*COUNT)
            h = bootstrap(rng,{key:val[ix] for key,val in z.items()},COUNT)
            reps.append(h)
            print(g,name,"new full",fmt((h["loss"][0]/h["baseline"][0])[:,0]))
        t = {key:np.mean([h[key] for h in reps],0) for key in z}
        ci = bounds(t["loss"]/t["baseline"])
        paid = bounds(t["loss"]/t["spent"])
        delta = bounds((t["loss"][:,:,0]-t["loss"][:,:,2])/t["baseline"][:,:,0])
        print("sigma",(.002,.004)[g],"n, signed bias×1000, full95, paid95, raw, paired new−QMC")
        for j,n in enumerate(DEPTHS):
            print(n,fmt(e.mean(0)[j]*1000,4),*(show(r) for r in ci[:,j].T),*(show(r) for r in paid[:,j].T),
                  fmt(ci[0,j]+k[j]/NREF),show(delta[:,j]))
    print("Clean true and extended forecasts")
    for name,y,a in zip(NAMES,q[-6:],f[-6:]):
        print(name,f"{y:.7f}",fmt(a[:,0],7))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        forecast(sys.argv[1]=="trial")
    print("CPU",process_time())
