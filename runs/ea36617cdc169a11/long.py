"""Descriptive extension to the published schedule. Unselected, fixed indices in the pulse cohort."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import sys

import numpy as np
from az import overlap as o, response
from train import NATIVE,cpp,initial,early
from predict import forecast
from pulse import impulses,swapped,response as physical
from records import save,load,DEV,stats
from scores import fscore,fmt,corr
from chunks import collect

SIZE=20
OBSERVED=16
STOPS=np.array([65536,131072,262144,524288,786432,1048576])
CUT=32768


def birth(seed):
    z=early(initial(seed),0,1024)
    v=early(z,1024,2048)
    a=impulses(z)[:,[0,3]].reshape(-1,3,10)
    u=swapped(v)[:,0]
    w=np.stack([early(v,2048,4096),*early(a,1024,4096).reshape(-1,2,3,10).transpose(1,0,2,3),early(u,2048,4096)],1)
    p,_,ok=forecast(w.reshape(-1,3,10),4096,STOPS,block=512)
    return dict(seed=seed,w=p.reshape(len(seed),4,len(STOPS),10),ok=ok.reshape(-1,4))


def lock():
    data=load("pulse")
    seed=data["seed"][:SIZE]
    u=data["late"][:SIZE]
    np.testing.assert_array_equal(data["w"][:SIZE,[0,9,12],-1],u[:,:3,0])
    np.testing.assert_array_equal(data["swaps"][:SIZE,0,-1],u[:,3,0])
    p,_,ok=forecast(u.reshape(-1,3,10),CUT,STOPS,block=512)
    save("longcut",seed=seed,w=p.reshape(SIZE,4,len(STOPS),10),ok=ok.reshape(SIZE,4))


@cache
def schedule():
    t=np.arange(1,STOPS[-1]+1)
    return np.c_[response.rates(2,0,len(t)),1/(1-.9**t),1/np.sqrt(1-.999**t)]


def suffix(seed,start):
    w=start.copy()
    arms=len(w)
    cfg=np.tile(np.array(NATIVE,np.int32),(arms,1))
    u=np.zeros((arms,7))
    t=CUT
    rng=np.random.default_rng([int(seed),5])
    path=[]
    for stop in STOPS:
        while t<stop:
            k=min(256,stop-t)
            x=rng.standard_normal((k,2,1024))
            cpp().run(k,arms,schedule()[t:],x,w,cfg,u)
            t+=k
        assert np.isfinite(w).all()
        path.append(w[:,0].copy())
    return np.stack(path,1)


def observe():
    seed=load("longcut")["seed"][:OBSERVED]
    first=load("longbirth")
    data=load("pulse")
    np.testing.assert_array_equal(first["seed"][:OBSERVED],seed)
    schedule()
    cpp()
    def part(cut):
        def run(i):
            return suffix(seed[i],data["late"][i])
        with ThreadPoolExecutor(1) as pool:
            result=[]
            for i in range(cut.start,cut.stop,2):
                job=pool.submit(run,i+1)
                result.extend([run(i),job.result()])
        return dict(seed=seed[cut],w=np.stack(result))
    collect("long",seed,part)


def scores():
    data=load("long")
    base=load("pulse")["late"][:OBSERVED,:,0]
    w=data["w"]
    n=o.oriented(w[:,:,-1])
    print("P8 descriptive true endpoint, full denominator",OBSERVED,"oriented counts N, coherent pulses ±, swapV",n.sum(0))
    f=fscore(w)
    print("mean oriented |f-.5| at",fmt(STOPS))
    for j in range(4):
        print(j,fmt(abs(f[n[:,j],j]-.5).mean(0)))
    for label,p in [("birth",load("longbirth")["w"][:OBSERVED]),("32768",load("longcut")["w"][:OBSERVED]),("persist",base[:,:,None])]:
        P=fscore(p)
        print(label,"correct dominant oriented by + input sign per arm, mean |f error|, natural R MSE/observed change from 32768")
        q=((P[:,:,-1]-.5)*(f[:,:,-1]-.5)>0)
        dr=((w[:,0,-1,2:6]-p[:,0,-1,2:6])**2).sum(1)
        u=((w[:,0,-1,2:6]-base[:,0,2:6])**2).sum(1)
        print(q.sum(0),fmt([abs(P[n[:,j],j,-1]-f[n[:,j],j,-1]).mean() for j in range(4)]),fmt(dr[n[:,0]].sum()/u[n[:,0]].sum()))
        a=physical(w[:,1,-1])-physical(w[:,2,-1])
        b=physical(p[:,1,-1])-physical(p[:,2,-1])
        print("aligned pulse difference, predicted, r",fmt([a.mean(),b.mean(),corr(a,b)]))
    flip=(f[:,0,-1]-.5)*(f[:,3,-1]-.5)<0
    print("terminal natural vs 2048 v swap flips",sum(flip),"of",sum(n[:,0]&n[:,3]))
    print("seed, birth f, prefix f, final f, sum of absolute input-contrast products and final v swap f (.5 placeholder for unformed)")
    pred=fscore(load("longbirth")["w"][:OBSERVED])
    for j,s in enumerate(data["seed"]):
        print(s,fmt([pred[j,0,-1],fscore(base)[j,0],f[j,0,-1],stats(w[j,0,-1])[4],f[j,3,-1]]))


if __name__=="__main__":
    if DEV:
        f=birth(np.arange(2380000,2380004))
        print("dev valid",f["ok"],"f",fscore(f["w"][:,0,-1]))
        assert len(schedule())==STOPS[-1]
    elif sys.argv[1]=="birth":
        save("longbirth",**birth(np.arange(2385000,2385000+SIZE)))
    else:
        {"lock":lock,"run":observe,"score":scores}[sys.argv[1]]()
