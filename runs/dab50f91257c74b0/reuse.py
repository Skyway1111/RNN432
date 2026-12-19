"""Post hoc warm and unamortized time for the frozen eightfold lattice."""
import os
import sys
from time import process_time

import numpy as np
from common import CACHE,CAPS,RANK,ROOT,STREAM,dev,read,weights,write
from direct import fast,state
from replicate import CASES
from timing import call,clear,direct,timed
from wall_score import interp
from scores import REPS,report,simultaneous


def grid(w,b):
    clear("lattice")
    cold,v=timed(call,w,"lattice8",b)
    warm,y=timed(call,w,"lattice8",b)
    assert v==y
    return np.array([warm,cold]),v


def pilot():
    z=read(ROOT/"replicate.npz")
    sel=[CASES.index((1,"refined",b)) for b in RANK]
    t=z["times"][:,sel]
    warm=z["target"][sel]*np.median(t[:,:,:,5]/t[:,:,:,1],axis=(0,2))
    rng=STREAM(2258060)
    rows=[]
    grid(dev(),0)
    for i in range(3):
        w=dev(i)
        seed=state(rng)
        x=w.flat()
        line=np.zeros(len(RANK))
        for j in rng.permutation(len(RANK)):
            n=max(65536,int(16*np.rint(warm[j]/16)))
            price=timed(fast,x,None,n,seed)[0]
            t,_=grid(w,RANK[j])
            line[j]=n*t[1]/price
        rows.append(line)
    cold=np.median(rows,axis=0)
    n=16*np.rint(np.stack([warm,cold],1)[:,:,None]*np.array([.45,1.,1.8])/16).astype(int)
    print("Calibrated counts, warm and cold",n[:,:,1],"CPU",process_time())
    write(CACHE/"reuse-n.npz",n=n)


def run():
    n=read(CACHE/"reuse-n.npz")["n"]
    order=read(ROOT/"timing.npz")["order"][48:64]
    gold=read(ROOT/"pred01.npz")["wide"]
    times=np.empty((len(order),len(RANK),2))
    sample=np.empty((*times.shape,3))
    load=[]
    grid(dev(),0)
    for j,i in enumerate(order):
        w=weights(1,i)
        rng=STREAM([2248060,i])
        load.append(os.getloadavg())
        for k in rng.permutation(len(RANK)):
            b=RANK[k]
            draw=lambda:direct(w,n[None,k],rng,None)[0]
            first=rng.integers(2)
            if first:
                sample[j,k]=draw()
            times[j,k],y=grid(w,b)
            assert y==gold[i,b,2,0]
            if not first:
                sample[j,k]=draw()
        print("reuse",j+1,"load",load[-1][0],"CPU",process_time(),flush=True)
    write(ROOT/"reuse.npz",order=order,n=n,times=times,iid=sample,load=np.array(load))


def score(p):
    print("\nPost hoc 8x lattice versus optimized fresh iid. Warm and one-off, same core, 16 direct bracket blocks.")
    z=read(ROOT/"reuse.npz")
    print("Load p10/50/90",np.percentile(z["load"][:,0],[10,50,90]))
    mass=p.boot
    # Timings from a small fixed subset. Resample those blocks independently as in the primary check.
    idx=STREAM(2247008).integers(len(z["order"]),size=(REPS,len(z["order"])))
    risks=[]
    draws=[]
    for j,b in enumerate(RANK):
        t=z["times"][:,j]
        curves=z["iid"][:,j]/t[:,:,None]
        r=np.median(curves,axis=0)
        v=np.median(curves[idx],axis=1)
        n=np.array([interp(a,u) for a,u in zip(z["n"][j],r)])
        nb=np.stack([interp(a,v[:,k]) for k,a in enumerate(z["n"][j])])
        e=(p.d.wide[:,b,2,0]-p.r)**2-p.se**2
        risk=n*e.mean()/p.v.mean()
        dist=nb*(mass@e)/(mass@p.v)
        risks.append(risk[0])
        draws.append(dist[0])
        def reuse(w,c):
            return np.divide(c-w,1-w,out=np.full_like(c,np.inf),where=w<1.)
        print(CAPS[b],"warm",report(risk[0],dist[0]),"cold",report(risk[1],dist[1]),
              "break-even K",report(reuse(*risk),reuse(*dist)),"counts",np.rint(n),"bracket",r.ravel())
        if (r[:,0]>=1).any() or (r[:,2]<=1).any():
            print("Outside bracket. Count uses endpoint extrapolation.")
    print("Warm simultaneous upper",simultaneous(np.array(risks),np.stack(draws,axis=1)))


if __name__=="__main__":
    if sys.argv[1]=="dev":
        pilot()
    elif sys.argv[1]=="score":
        from scores import Panel
        score(Panel(1))
    else:
        run()
