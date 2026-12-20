"""Matched placement of target and fifth; integration over the same raw interval."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri

from challenge import B, draw
from common import ROOT, copies, persist
from gates import integrate, lookup
from probe import learners

LAYOUTS = [(1,0,2),(1,2,0),(2,1,0),(0,1,2)]


def assay(w,seed,n):
    pairs,_,rank,_ = draw(seed)
    rank = rank[:n]
    row = np.arange(n)
    inputs = pairs[0][1][:n][row[:,None],rank]
    low = ndtri(ndtr(inputs[:,3])*5/6)
    filler = np.random.default_rng([seed[0],seed[1],1]).integers(5,10,n)
    slots = np.stack([rank[:,1],rank[:,4],rank[row,filler]],1)
    ordered = np.sort(slots,axis=1)
    out = []
    for y,f,s in LAYOUTS:
        alt = rank.astype(np.int32)
        alt[:,1],alt[:,4],alt[row,filler] = ordered[:,y],ordered[:,f],ordered[:,s]
        x = np.empty_like(inputs)
        x[row[:,None],alt] = inputs
        np.testing.assert_array_equal(np.argsort(-x,axis=1),alt)
        mass = integrate(w,x,alt,low)
        hit = lookup(w,x,alt)
        v = mass[:,:,:,1]-hit[:,:,None,1]
        d = hit[:,:,None,0]-mass[:,:,:,0]
        out.append(np.stack([v,d],-1).sum(1))
    return np.stack(out,1)


def acquire(lo,hi,n):
    a,b = learners("open"),learners("transfer")
    t = process_time()
    data = []
    for i in range(lo,hi):
        w = np.stack([copies(a[i],i)[0],b[i]])
        data.append(assay(w,[5434900,i],n))
        if (i+1)%8==0:
            print(i+1,"placement CPU",round(process_time()-t,2))
    persist(f"timing{lo}",obs=np.stack(data),n=n,starts=np.arange(lo,hi),layouts=np.array(LAYOUTS))


def report():
    from report import bands
    data = []
    for lo in range(0,192,48):
        with np.load(ROOT/f"timing{lo}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(lo,lo+48))
            n = int(z["n"])
            data.append(z["obs"]*1000/n)
    a = np.concatenate(data)
    print("\nConditional K=1 matched placement n",n,"open .002, transfer clean. F early/late, Y late/early. V5, Delta.")
    print("Each block fixed, arrival, downstream, full ×1000",a.mean(0))
    v = a[...,0]
    s = .5*(v[:,:,:,1]-v[:,:,:,0]+v[:,:,:,3]-v[:,:,:,2])
    f,y = s[:,:,0]-s[:,:,1],s[:,:,2]-s[:,:,3]
    print("Arrival nonlinear Shapley effect x1000 per layout",s.mean(0))
    bands({"F early - late":f,"F difference - Y":f-y},5438016,"timing follow-up")
    bands({"Y late - early":y,"F plus Y":f+y},5438017,"supplement",False)


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439090)[:2]
    assay(w,[5439091,0],512)
    t = process_time()
    r = assay(w,[5439091,1],B)
    print("all 4 layouts strictly ranked, finite",np.isfinite(r).all(),"CPU",process_time()-t)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        acquire(*map(int,sys.argv[1:]))
