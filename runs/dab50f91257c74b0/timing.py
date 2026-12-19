"""One-core, randomized interleaving. Runtime calibration never reads reference labels."""
import gc
import os
import sys
from time import perf_counter_ns, process_time

import numpy as np

from common import CAPS, RANK, GAP, LEVEL, ROOT, CACHE, STREAM, dev, weights, write, digest
from direct import fast, state
from controls import clear_lattice, inputs, outer, points, stagger, lattice_module
from az.estimators import rank
import gap
import refine

MECH=("refined","rank","gap","plain")
TIME=MECH+("stagger","lattice","denseq","sobol","secant","lattice2","lattice4","lattice8")
KIND=("fresh64","bank64","fresh32")
SIZES=np.round(4*2.**(np.arange(33)/2)).astype(int)*16
ATTACK=np.array([.8,1.,1.2])


def valid(name,b):
    if name=="secant":
        return b<4
    return b in (GAP if name in ("gap","plain") else RANK)


def call(w,name,b):
    cap=int(CAPS[b])
    n=cap//LEVEL
    if name=="refined":
        return refine.estimate(w,cap)[0]
    if name=="rank":
        return rank.estimate(w,cap)[0]
    if name=="gap":
        return gap.estimate(w,cap)[0]
    if name=="plain":
        y=gap.predict(gap.pack(w),*gap.geometry(gap.multiplicity(cap)),cap,gap.NO_SPLIT)[0]
        return float(np.clip(y,0.,1.))
    if name=="stagger":
        return stagger(w.flat(),n,False)[0]
    if name=="secant":
        from az.estimators import race_local
        return race_local.solve(w,n,"secant")[0]
    if name.startswith("lattice") and name!="lattice":
        cap*=int(name[-1])
        name="lattice"
    return points(w.flat(),cap,name,False)[0]


def clear(name):
    if name=="refined":
        refine.grid.cache_clear()
    elif name=="rank":
        rank.rule.cache_clear()
    elif name in ("gap","plain"):
        gap.geometry.cache_clear()
    elif name=="stagger":
        outer.cache_clear()
        refine.grid.cache_clear()
    elif name in ("lattice","denseq"):
        clear_lattice()
    elif name=="sobol":
        inputs.cache_clear()
    else:
        raise ValueError(name)


def timed(fn,*args):
    start=perf_counter_ns()
    y=fn(*args)
    return perf_counter_ns()-start, y


def measured(w,names,budgets,rng,oneoff):
    """Each one-off run starts with no cached geometry. Warm trials have a separate primer."""
    times=np.full((len(TIME),len(CAPS),2),np.nan)
    jobs=[(i,name,b) for i,name in enumerate(TIME) for b in budgets if name in names and valid(name,b)]
    rng.shuffle(jobs)
    for i,name,b in jobs:
        if oneoff and i<8:
            clear(name)
            times[i,b,1],v=timed(call,w,name,b)
        else:
            v=call(w,name,b)
        times[i,b,0],z=timed(call,w,name,b)
        assert v==z
    return times


def direct(w,matrix,rng,bank):
    """Return nanoseconds for independent Gaussian inputs and an optimistic cached bank."""
    flats=[w.flat(),w.flat(),w.flat().astype("f")]
    seed=state(rng)
    times=np.full(matrix.shape,np.nan)
    order=np.argwhere(matrix>0)
    rng.shuffle(order)
    for key in order:
        ix=tuple(key)
        i=key[0]
        n=int(matrix[ix])
        x=bank if i==1 else None
        times[ix]=timed(fast,flats[i],x,n,seed)[0]
    return times


def matched(warm,curve):
    med=np.nanmedian(warm,axis=0)
    k=np.zeros((len(KIND),*med.shape),np.int64)
    for i,t in enumerate(np.median(curve,axis=0)):
        x=np.maximum.accumulate(t)
        y=np.interp(med,x,SIZES)
        k[i]=np.where(np.isfinite(y),np.maximum(16,16*np.round(y/16)),0).astype(np.int64)
    return k


def calibrate(test):
    import warnings
    warnings.filterwarnings("ignore",message="All-NaN slice encountered")
    order=STREAM(2246000).permutation(192)
    rng=STREAM(2246001)
    rows=1 if test else 16
    budgets=[0,3,8] if test else range(len(CAPS))
    starts=[]
    base=dev()
    for name in MECH+("lattice",):
        starts.append(timed(call,base,name,0)[0])
    print("First calls in ms",np.round(np.array(starts)/1e6,3))
    bank=rng.standard_normal((10,int(SIZES[-1])))
    bank_sizes=np.broadcast_to(SIZES,(len(KIND),len(SIZES)))
    gc.disable()
    trials=[]
    curve=[]
    load=[]
    verify=[]
    probes=[]
    for block,i in enumerate(order[:rows*2]):
        w=base if test else weights(1,i)
        load.append(os.getloadavg())
        if block==rows:
            counts=matched(np.stack(trials)[:,:4],curve)
            # Warm full precision bracket and direct one-off verification.
            keep=counts[:1]
            schedule=(np.round(keep[...,None]*ATTACK/16)*16).astype(np.int64)
            a=np.stack(curve)
            print("Calibration reference throughput per row at 65536",np.median(a[:,:,20],axis=0)/SIZES[20])
        if block<rows:
            check=lambda: curve.append(direct(w,bank_sizes,rng,bank))
        else:
            check=lambda: verify.append(direct(w,schedule,rng,bank))
        if block%2==0:
            check()
        trials.append(measured(w,TIME,budgets,rng,True))
        if block%2==1:
            check()
        print("block",block,"load",round(load[-1][0],2),"CPU",round(process_time(),2),flush=True)
    if not test:
        for g in (0,2,6):
            probes.append([measured(weights(g,i),MECH,[0,3,6,8],rng,False)[:4,:,0]
                           for i in order[:8]])
    data=dict(order=order,load=np.array(load),sizes=SIZES,first=np.array(starts),timing=np.stack(trials),
              curve=np.stack(curve),target=counts,applied=schedule,verified=np.stack(verify),probes=np.array(probes))
    print("calibration",digest(data),"CPU",process_time())
    if not test:
        write(ROOT/"timing.npz",**data)
    return data


def paired():
    """Verify fresh sampler and warm solver on each .002 model, two interleaved trials."""
    rng=STREAM(2246002)
    goal=np.load(ROOT/"timing.npz")["target"][0,:,:,0]
    assert np.count_nonzero(goal)==32
    times=np.full((192,4,len(CAPS),2,2),np.nan)
    sample=np.zeros((192,4,len(CAPS),2),np.int32)
    load=[]
    for j,i in enumerate(rng.permutation(192)):
        w=weights(1,i)
        seed=state(STREAM([2246003,i]))
        flat=w.flat()
        jobs=np.argwhere(goal>0)
        rng.shuffle(jobs)
        for a,b in jobs:
            v=call(w,MECH[a],b) if j==0 else None
            mix=rng.integers(2)
            for r in range(2):
                for t in (mix^r,1^mix^r):
                    if t:
                        elapsed,h=timed(fast,flat,None,int(goal[a,b]),seed)
                        sample[i,a,b,r]=h
                    else:
                        elapsed,y=timed(call,w,MECH[a],b)
                        assert v is None or y==v
                        v=y
                    times[i,a,b,r,t]=elapsed
        load.append(os.getloadavg())
        if j%16==15:
            print("paired",j+1,"CPU",round(process_time(),2),flush=True)
    write(ROOT/"paired.npz",times=times,sample=sample,n=goal,load=np.array(load))


if __name__=="__main__":
    print("Core",os.sched_getaffinity(0),"CPU start",process_time())
    if sys.argv[1]=="paired":
        paired()
    else:
        calibrate(sys.argv[1]=="dev")
