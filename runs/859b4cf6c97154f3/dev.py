"""Development-only selection, forecast and controls."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time

import numpy as np

from model import CACHE, RNG, NAMES, batches, gate, prefix
from study import identify, forecast, fork

TAPS=(1,16,64,256,1024)
DESIGNS=((1,128),(1,256),(1,512),(2,256),(4,256))


def evaluate(w,x,j):
    return np.stack([gate(m,x,j) for m in w.reshape(-1,432)]).reshape(*w.shape[:-1],9)


def pilot(i):
    f=np.load(CACHE/f"dev{i}.npz") if (CACHE/f"dev{i}.npz").exists() else None
    s=f["s"] if f is not None else prefix(2360100+i,2360200+i)
    x=RNG(2360300+i).normal(size=(2048,10))
    j,e,k=identify(s[0],x)
    assert f is None or j==f["j"]
    x=RNG(2360400+i).normal(size=(2048,10))
    q=batches(RNG(2360500+i),1024)
    for site in set([e,j]):
        predicted=[]
        for block,n in DESIGNS:
            a=forecast(s,site,2360600+i,block,n)
            predicted.append(evaluate(a,x,site))
        z,rs,end,err,_=fork(s,site,q,list(range(len(NAMES))))
        v=evaluate(z,x,site)
        if site==j and f is not None:
            np.testing.assert_allclose(v[:3],f["out"][:3],atol=2e-7)
        np.savez(CACHE/f"dev2{i}_{site}.npz",s=s,j=site,e=e,y=gate(s[0],x,site),
                 z=v,p=predicted,r=rs,err=err,w=z[:3])
    return i


def report(n):
    files=[np.load(k) for i in range(n) for k in CACHE.glob(f"dev2{i}_*.npz")]
    s,j,e,y,z,r,fp=[np.stack([f[k] for f in files]) for k in ("s","j","e","y","z","r","p")]
    pos=y[:,-1]>0
    print("dose error",max(f["err"] for f in files))
    for group in (pos,~pos):
        if not group.any(): continue
        print("a sign +",group is pos,sum(group))
        for a,t in [(2,64),(4,1024)]:
            v=z[group,:,a]
            print("t",t,"mode rolechange qabs-vs-j, excess, abs, RMSE, acc, CE, veto, beta, a, edit")
            for k,name in enumerate(NAMES[:v.shape[1]]):
                print(f"{name:2}",np.r_[(v[:,0,0]!=v[:,k,0]).mean(), (v[:,k,0]!=j[group]).mean(),v[:,k,1:].mean(0), r[group,k,a,7].mean()].round(4))
        for u,(a,t) in enumerate([(2,64),(4,1024)]):
            truth=z[group,1,a,1]-z[group,2,a,1]
            print("truth",t,truth.round(4))
            for b,design in enumerate(DESIGNS):
                fit=fp[group,b,1,u,1]-fp[group,b,2,u,1]
                print(design,"RMSE/zero, sign, jacc",np.sqrt(np.mean((fit-truth)**2)/np.mean(truth**2)),
                      (fit*truth>0).mean(),(fp[group,b,:,u,0]==z[group,:3,a,0]).mean())


if __name__=="__main__":
    n=int(sys.argv[1])
    timer=process_time()
    if len(sys.argv)>2:
        with ThreadPoolExecutor(2) as pool:
            for i in pool.map(pilot,range(int(sys.argv[2]),n)):
                print(i,"cpu",process_time()-timer)
    report(n)
