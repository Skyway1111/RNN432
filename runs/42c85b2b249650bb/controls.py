"""Partial correction vs the same instantaneous step length, no target access."""
import sys

import numpy as np

from az import learner
from az.native import F32, INT, kernel
from panels import observe, panels
from paths import ROOT, grids, load, put, stats, variant


def early(w,x,mode):
    fn = kernel(ROOT/"controls.cpp","early",(F32,INT,F32,INT,F32),
                "-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-strict-aliasing")
    s = np.zeros((3,432),np.float32)
    s[0] = w
    audit = np.zeros((1024,2),np.float32)
    assert x.shape==(4096,10,128)
    fn(s,1024,x[:1024],mode,audit)
    out = [s[0].copy()]
    for t in (1024,2048):
        learner.advance(s,t,x[t:2*t])
        out.append(s[0].copy())
    return np.stack(out),audit


def check(g):
    w = load("dev0")[0]
    for k,tag in zip("AB","DF"):
        x = g[k]
        for mode,name in ((0,k),(3,tag)):
            out,_ = early(w,x,mode)
            ref = load("dev"+name)[0,:3]
            print("branch",k,mode,"vs registered",np.max(abs(out-ref),axis=1))
            assert np.array_equal(out,ref)
        out,a = early(w,x,2)
        assert np.isfinite(out).all()
        print("norm control max rel mismatch at ticks >=16",a[15:,1].max())
        assert a[15:,1].max()<1e-3
        s = np.zeros((3,432),np.float32)
        s[0] = w
        b = np.concatenate([x[:1024]]*4,axis=2)
        variant(s,0,b,1)
        # Fourfold input repetition leaves g fixed up to accumulation roundoff.
        out,_ = early(w,x,1)
        print("ratio .50 vs 4x rows, 1024 |W| max diff",np.max(abs(out[0]-s[0])))


def generate(g):
    w = load("test0")
    q = panels("test")
    for mode,name in ((1,"H"),(2,"L")):
        for k in "AB":
            results = [early(row,g[k],mode) for row in w]
            p,a = [np.stack(z) for z in zip(*results)]
            if mode==2:
                print(k,"scale 5/50/95%",np.quantile(a[:,1:,0],[.05,.5,.95]),
                      "max norm relative error",a[:,:,1].max(),"at >=16",a[:,15:,1].max())
            put("test"+name+k,p)
            put("choice"+name+k,observe(p,q)[0].argmax(-1).astype(np.int8))
    print(stats())


if __name__=="__main__":
    g = grids(4096)
    check(g)
    if sys.argv[1]=="run":
        generate(g)
