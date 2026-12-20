"""Interpolate second-moment corrections from unrelated frozen weights."""
import sys
import numpy as np
from az import learner
from az.native import F32,I32,INT,kernel
from panels import observe,panels
from paths import ROOT,grids,load,put,stats


def design():
    rates = []
    for a in np.load(ROOT/"noise.npz").values():
        full,g,m = a[:,0,0],a[:,2,0],a[:,2,1]
        rates.append(np.median((full-m)/(g-m),axis=0).clip(0,1))
    print("stationary q for a,R,O",np.array(rates))
    # Undo the stationary mhat contribution. step reinstates the finite-time term.
    q = np.linspace(*rates,num=1024)
    n = np.rint(1024*(1+18*q)/19).astype(np.int32)
    print("effective sizes",n[0],n[-1])
    return n


def run(w,x,n):
    fn = kernel(ROOT/"variance.cpp","calibrated",(F32,INT,I32,F32),
                "-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-strict-aliasing")
    s = np.zeros((3,432),np.float32)
    s[0] = w
    fn(s,1024,n,x[:1024])
    out = [s[0].copy()]
    for t in (1024,2048):
        learner.advance(s,t,x[t:t*2])
        out.append(s[0].copy())
    return np.stack(out)


if __name__=="__main__":
    n = design()
    g = grids(4096)
    for k,j in zip("AB","DF"):
        ref = run(load("dev0")[0],g[k],np.full_like(n,128))
        d = np.max(abs(ref-load("dev"+j)[0,:3]),axis=1)
        print("constant 128 vs original",k,d)
        assert d[0] < 2e-6
    if sys.argv[1]=="run":
        for k in "AB":
            w = np.stack([run(row,g[k],n) for row in load("test0")])
            put("testV"+k,w)
            put("choiceV"+k,observe(w,panels("test"))[0].argmax(-1).astype(np.int8))
    print(stats())
