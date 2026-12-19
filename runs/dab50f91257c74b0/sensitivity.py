"""Post hoc implementation sensitivity on old development weights only."""
from time import perf_counter_ns
import sys
import os

import numpy as np
import gap
import refine
import sweep

from common import CAPS,LEVEL,ROOT,STREAM,dev,read,write
from direct import fast,state
from timing import call

# Solver matches are the original timing comparison's central counts.
CASES=(("refined",0),("refined",3),("refined",6),("refined",8),
       ("plain",0),("plain",2),("plain",3),("gap",3))


def kernel(w,method,b):
    cap=int(CAPS[b])
    if method=="refined":
        n=cap//LEVEL
        x,idx,_,_,f,H=refine.grid(n)
        a,r,o=(np.ascontiguousarray(v.T) for v in w)
        out=np.zeros((len(x),8))
        budget=cap-refine.SETUP-refine.LINE*len(x)
        fn=sweep.native()
        run=lambda:fn(len(x),H,a,r,o,x,idx,budget,out)
        run()
        expected=call(w,method,b)
        np.testing.assert_allclose(expected,(f*out[:,:3]).sum(),atol=1e-10)
        return run
    flat=gap.pack(w)
    f,r=gap.geometry(gap.multiplicity(cap))
    counts=np.zeros(20,np.int32)
    lib=gap.lib()
    mode=gap.PRIMARY if method=="gap" else gap.NO_SPLIT
    args=(flat.ctypes.data,f.ctypes.data,len(f),r.ctypes.data,mode,cap,gap.GEOMETRY,counts.ctypes.data,None)
    def run():
        # Keep the arrays alive alongside their raw pointers.
        assert flat.size==432 and f.shape[1]==24 and r.size==18
        counts.fill(0)
        return lib(*args)
    assert run()==call(w,method,b)
    return run


def trial(test):
    center=read(ROOT/"bracket.npz")["center"]
    rng=STREAM(2257010)
    timings=[]
    load=[]
    for i in range(1 if test else 6):
        w=dev(i)
        flat=w.flat()
        seed=state(rng)
        for rep in range(1 if test else 3):
            load.append(os.getloadavg())
            times=np.empty((len(CASES),5))
            for j in rng.permutation(len(CASES)):
                method,b=CASES[j]
                k=("refined","rank","gap","plain").index(method)
                n=int(center[k,b,0])
                x=rng.standard_normal((10,n))
                pure=kernel(w,method,b)
                tests=[lambda:call(w,method,b),pure,lambda:fast(flat,None,n,seed),
                       lambda:fast(flat,rng.standard_normal((10,n)),n,seed),lambda:fast(flat,x,n,seed)]
                loops=max(1,16384//n)
                for item in rng.permutation(len(tests)):
                    fn=tests[item]
                    start=perf_counter_ns()
                    for _ in range(loops):
                        fn()
                    times[j,item]=(perf_counter_ns()-start)/loops
            timings.append(times)
        print("dev",i,flush=True)
    if not test:
        write(ROOT/"sensitivity.npz",elapsed=np.stack(timings),load=np.array(load))
    print("wrapper native fresh-vector fresh-NumPy cached, microseconds",np.median(timings,axis=0)/1000)


def score(p):
    s=read(ROOT/"sensitivity.npz")["elapsed"]
    print("\nOld development weights only, post hoc sensitivity. Median native/wrapper, PCG/vector, cached/vector.")
    for j,(method,b) in enumerate(CASES):
        t=s[:,j]
        print(method,CAPS[b],*(np.median(t[:,a]/t[:,c]) for a,c in [(1,0),(3,2),(4,2)]))
    pair=read(ROOT/"paired.npz")
    print("Empirical paired warm direct sampler risk / expected at initial calibrated counts")
    for j,method in enumerate(("refined","rank","gap","plain")):
        ix=pair["n"][j]>0
        n=pair["n"][j,ix]
        y=pair["sample"][:,j,ix,:]/n[None,:,None]
        u=((y-p.r[:,None,None])**2).mean(2)-p.se[:,None]**2
        print(method,u.mean(0)*n/p.v.mean())
    print("Float32 pilot net hit differences versus f64, 32768 inputs per primary model")
    z=p.o.pilot[:,3]-p.o.pilot[:,2]
    print("different count",np.sum(z!=0),"max absolute",np.max(abs(z)),"mean signed proportion",z.mean()/32768)


if __name__=="__main__":
    trial(sys.argv[1]=="dev")
