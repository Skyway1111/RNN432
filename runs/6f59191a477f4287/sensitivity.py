"""Re-price the same crossover rows, giving only Gaussian the unused late budget or free completion."""
import sys
from time import perf_counter
import numpy as np
from scipy.special import ndtri

from audit import P, TILT, integrate
from crossover import EARLY, FRACTION, LATE, schedule
from design import lines
from experiments import conditional_integral as ci, gap_lines
from az import panel
from rules import LINE, NODE, SETUP, points, trials
from stats import CAP, LEVEL, HERE, band, resample, show, truth, rng


def replay(pair, b, n, reference):
    ce, cl, g, p, _ = schedule(n)
    out = np.empty((EARLY,LATE,2,4))
    for engine,reps in enumerate((g,p)):
        for r in range(EARLY):
            unit,idx,q,coef,_,imp = lines(reps,rng(5195100+engine,b,n,r),TILT)
            x = ndtri(unit*ci.TOP)
            setup = SETUP+LINE*len(x)
            if engine:
                spec,t = trials(x,idx,q,rng(5195103,b,n,r),P[idx[:,2]-2],.65,"edge")
                setup += NODE*len(t)
                k = idx[:,2].astype(np.int64)
                dense = setup + np.cumsum(17+288*(k-1)+spec[:,0]*(204+288*(9-k)))
            mass = coef.cumsum()
            for s,w in enumerate(pair):
                y = points(w,x,spec,t) if engine else integrate(w,x,idx,2**45)
                work = setup+y[:,1].cumsum()
                pred = 1-(coef*imp*(1-y[:,0])).cumsum()/mass
                old = reference[r+engine*EARLY,s]
                end = np.searchsorted(work,ce,side="right")
                assert end == old[2] and work[end-1]==old[-1] and abs(pred[end-1]-old[0]) < 1e-11
                if engine:
                    pos = np.searchsorted(dense,ce,side="right")
                    out[r,:,s,2] = pred[-1]
                    out[r,:,s,3] = pred[pos-1]
                else:
                    pooled = ce+cl-reference[2*EARLY:,s,1]+SETUP
                    pos = np.searchsorted(work,pooled,side="right")
                    out[r,:,s,0] = pred[pos-1]
                    out[r,:,s,1] = pred[-1]
                assert np.all(pos>0)
    return out


def score(raw,z):
    p = truth(0,np.arange(32,192)).mean(-1)
    v = p*(1-p)/(1-2**-22)
    orig = raw[:,:,:2*EARLY,: ,0].reshape(len(raw),4,2,EARLY,2).transpose(0,1,3,4,2)
    late = raw[:,:,2*EARLY:,:,0][:,:,None,:,:,None]
    early = np.concatenate([np.broadcast_to(orig[:,:,:,None],(*z.shape[:-1],2)),z],axis=-1)
    y = FRACTION*early+(1-FRACTION)*late
    err = ((y-p[:,None,None,None,:,None])**2).mean((2,3))-v[:,None,:,None]/(2**22)
    iid = v[:,None,:]/(CAP[None,:,None]//2880)
    a,b = resample(np.concatenate([err,iid[...,None]],-1),5198006)
    def effect(x):
        y = (x[...,:-1]/x[..., -1:]).mean((-2,-3))
        return np.stack([y[...,1]-y[...,2],y[...,1]-y[...,3],y[...,4]-y[...,3],
                         y[...,5]-y[...,2],y[...,2]-y[...,0]],-1)
    print("All direction-zero early predictions, row counts and completed prices match direct calls.")
    print("Pooled iid ratios G H G-share G-free H-free H-dense-early")
    print((a[...,:-1]/a[...,-1:]).mean((0,1)).round(7))
    print("G-share reuses one setup and all unused late work. Free ignores only early stops.")
    print("H-dense-early charges all columns to early points alone, tests included. All layouts identical.")
    show(band(effect(a),effect(b)),["H-Gshare","H-Gfree","Hfree-Gfree","Hdense-Gshare","Gshare-G"])


if __name__ == "__main__":
    with np.load(HERE/"crossover.npz") as f:
        data=f["data"]
    path=HERE/"stress.npz"
    if sys.argv[1]=="score":
        with np.load(path) as f: score(data,f["data"])
    else:
        pair = np.stack([gap_lines.perturbed(panel.terminals(),0,s) for s in (0,1)],axis=1)
        tic=perf_counter()
        nb = 1 if sys.argv[1]=="smoke" else 160
        rows=[]
        for i in range(nb):
            rows.append([replay(pair[i+32],i+32,int(n),data[i,j]) for j,n in enumerate(LEVEL)])
            if i==0 or (i+1)%16==0: print("repriced",i+32,"elapsed",round(perf_counter()-tic,2),flush=True)
        if nb==160:
            np.savez_compressed(path,data=rows)
            score(data,np.array(rows))
