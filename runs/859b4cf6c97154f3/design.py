"""Pre-outcome split, simulations and deterministic sizes."""
import numpy as np

from model import CACHE, RNG, NAMES, advance, batches, matrices
from pressure import pressure
from study import identify, forecast, fork

COUNT = 320
EARLY = 160
REPEAT = 64
TAPS = (1,16,64,256,1024)
MAIN = tuple(range(25))
SECOND = (0,1,2,5,6,7,8,9,10,11,12,13,14,15,16,19,20,23,24)
SHORT = (0,1,2)
REPL = (0,1,2,10,12,14,24)
PREDICT = (0,15,16,25,26,1,2)


def prepare(i, pilot=False):
    from model import init
    base=2360000 if pilot else None
    s=init(base+100+i if pilot else 2362000+i)
    rng=RNG(base+200+i if pilot else 2364000+i)
    rows=[]
    for t in range(0,8192,256):
        advance(s,t,batches(rng,256))
        if t+256 in [4096,8192]:
            rows.append(s.copy())
    return np.array(rows)


def lock(s,i,j,age=8192,pilot=False):
    key=(2360900 if pilot else 2372100,i,age)
    x=RNG(key).normal(size=(2048,10))
    force,change=pressure(s.astype(float),j,x,age)
    m=PREDICT if age==8192 else PREDICT[:3]
    q=forecast(s,j,(2361000 if pilot else 2372200,i,age),1,256,modes=m,age=age)
    return force, change, q


def forecasts(i,pilot=False):
    s=prepare(i,pilot)
    out={"s":s}
    for age,state in [(4096,s[0]),(8192,s[1])]:
        x=RNG((2361100 if pilot else 2372000,i,age)).normal(size=(2048,10))
        j,e,k=identify(state[0],x)
        out[f"which{age}"]=np.array([j,e,k])
        if age==8192 or i<EARLY:
            a,b,c=lock(state,i,j,age,pilot)
            out[f"force{age}"],out[f"row{age}"],out[f"pred{age}"]=a,b,c
        if age==8192 and state[0,e]<0:
            a,b,c=lock(state,i,e,age,pilot)
            out["forceE"],out["rowE"],out["predE"]=a,b,c
    return out


def acquire(s,j,i,key,pilot=False):
    suffix={"main":2366000,"neg":2366000,"early":2370100,"repeat":2371000}
    modes={"main":MAIN,"neg":SECOND,"early":SHORT,"repeat":REPL}[key]
    age=4096 if key=="early" else 8192
    seed=2360500+i if pilot else suffix[key]+i
    x=batches(RNG(seed),1024)
    w,stats,states,err,donor=fork(s,j,x,modes,TAPS,age)
    out=dict(w=w,stats=stats,err=err,donor=donor)
    # Release all three principal branches together. Other controls end at 1024.
    if key in ("main","neg"):
        del x
        rng=RNG(2361200+i if pilot else 2370500+i)
        for t in range(0,2048,256):
            x=batches(rng,256)
            for z in states[:3]:
                advance(z,age+1024+t,x)
        out["release"]=states[:3,0].copy()
    return out
