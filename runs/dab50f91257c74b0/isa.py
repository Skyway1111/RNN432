"""Post hoc instruction set sensitivity on the same core, geometry and numerical forecasts."""
import ctypes as ct
from functools import cache
import os
import sys
from time import process_time
import numpy as np

import direct
import gap
import sweep
from common import CACHE,CAPS,ROOT,STREAM,dev,read,weights,write
from forecast import INDEX
from timing import call,timed

CASES=tuple(("refined",b) for b in (0,2,3,6,8))+tuple(("plain",b) for b in range(4))
BLOCKS=(1,4,8,16)


def install():
    def load(lib,symbol,ref):
        fn=getattr(ct.CDLL(str(CACHE/(lib+"256.so"))),symbol)
        fn.argtypes=ref.argtypes
        fn.restype=ref.restype
        return fn
    direct.lib=ct.CDLL(str(CACHE/"direct256.so"))
    direct.lib.speed.argtypes=[direct.P,direct.P,direct.I,direct.P,direct.I,direct.I]
    direct.lib.gaussian.argtypes=[direct.P,direct.P,direct.I]
    direct.lib.gaussian.restype=None
    rank=load("sweep","sweep",sweep.native())
    race=load("gap","solve",gap.lib())
    sweep.native=cache(lambda:rank)
    gap.lib=cache(lambda:race)


def check():
    rng=STREAM(2258050)
    seed=direct.state(rng)
    small=seed.copy()
    small.ravel()[:16]=seed[:,:4].ravel()
    expected=direct.gaussian(seed,512).reshape(-1,8)[:,:4]
    x=rng.standard_normal((10,32768))
    values=[(direct.classify(dev(i).flat(),x),[call(dev(i),*c) for c in CASES]) for i in range(6)]
    install()
    actual=direct.gaussian(small,256).reshape(-1,4)
    np.testing.assert_array_equal(small.ravel()[:16],seed[:,:4].ravel())
    np.testing.assert_allclose(actual,expected,atol=2e-15,rtol=2e-15)
    print("AVX2 xoshiro256++ max error",abs(actual-expected).max())
    times=np.empty((6,5,len(BLOCKS)))
    for i,(gold,preds) in enumerate(values):
        w=dev(i)
        flat=w.flat()
        np.testing.assert_allclose([call(w,*c) for c in CASES],preds,atol=1e-12,rtol=0)
        for k in BLOCKS:
            assert direct.fast(flat,x,32768,small,k)==np.count_nonzero(gold[0]==gold[1])
            s=small.copy()
            y=direct.gaussian(s,1024)
            h=direct.fast(flat,None,1024,small,k)
            assert h==direct.fast(flat,y,1024,small,k)
            np.testing.assert_array_equal(s,small)
        for r in range(5):
            for j in rng.permutation(len(BLOCKS)):
                times[i,r,j]=timed(direct.fast,flat,None,65536,small,BLOCKS[j])[0]/65536
    speed=np.median(times,axis=(0,1))
    k=BLOCKS[np.argmin(speed)]
    print("Old dev AVX2 ns/input K=1,4,8,16",speed,"use",k)
    write(CACHE/"unroll.npz",speed=speed,k=k)


def run():
    choice=read(CACHE/"unroll.npz")
    k=int(choice["k"])
    counts=read(ROOT/"bracket.npz")["center"]
    target=np.array([counts[INDEX[m],b,0] for m,b in CASES])
    sizes=np.rint(target[:,None]*np.array([.45,1.,1.8])/16).astype(int)*16
    installed=read(ROOT/"pred01.npz")["table"]
    install()
    for c in CASES:
        call(dev(),*c)
    t=np.empty((192,len(CASES),4))
    err=np.empty((192,len(CASES)))
    load=[]
    for row,i in enumerate(STREAM(2248050).permutation(192)):
        rng=STREAM([2248051,i])
        s=direct.state(rng)
        w=weights(1,i)
        flat=w.flat()
        for j in rng.permutation(len(CASES)):
            m,b=CASES[j]
            for h in rng.permutation(4):
                if h:
                    t[i,j,h]=timed(direct.fast,flat,None,int(sizes[j,h-1]),s,k)[0]
                else:
                    t[i,j,h],v=timed(call,w,m,b)
                    err[i,j]=abs(v-installed[i,b,INDEX[m],0])
                    assert err[i,j]<1e-10,(i,m,b,v,err[i,j])
        load.append(os.getloadavg())
        if row%16==15:
            print("AVX2 replay",row+1,process_time(),flush=True)
    write(ROOT/"isa.npz",times=t,n=sizes,err=err,load=np.array(load),**choice)


def score(q):
    from scores import report
    from wall_score import interp,resample
    z=read(ROOT/"isa.npz")
    print("\nPost hoc AVX2 rebuild on same CPU. Old dev ns/row for K",BLOCKS,z["speed"],"use",z["k"])
    print("Load p10/50/90",np.percentile(z["load"][:,0],[10,50,90]),"max replay error",z["err"].max())
    for j,(m,b) in enumerate(CASES):
        t=z["times"][:,j]
        r=t[:,1:]/t[:,:1]
        elapsed=np.median(r,axis=0)
        n=interp(z["n"][j],elapsed)
        draws=interp(z["n"][j],np.median(r[resample(q.m)],axis=1))
        e=q.errors(b,m)
        print(m,CAPS[b],"warm",report(n*e.mean()/q.v.mean(),draws*(q.boot@e)/(q.boot@q.v)),
              "n",round(float(n)),"iid/solver bracket",elapsed)
        if not elapsed[0]<1<elapsed[2]:
            print("Outside bracket. Count uses endpoint extrapolation.")


if __name__=="__main__":
    if sys.argv[1]=="dev":
        check()
    elif sys.argv[1]=="score":
        from scores import Panel
        score(Panel(1))
    else:
        run()
