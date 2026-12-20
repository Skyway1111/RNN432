"""Forecast the 432 weights and optional choices from a flat initialization."""
import argparse
import time
from functools import lru_cache

import numpy as np
from fit import METHODS,mpredict,prior,probabilities
from panels import observe
from paths import AGES,ROOT,stream,virtual,stats


@lru_cache(maxsize=1)
def design(method):
    if method=="A":
        return [stream(0)]
    a,b = stream(0),stream(1)
    if method in ("E","K"):
        return [a,b]
    u = np.concatenate([a,b],axis=2)
    if method=="C":
        return [np.concatenate([u[::2],u[1::2]],axis=2)]
    return [u]


def forecast(w0,x=None,method="E"):
    w0 = np.asarray(w0,dtype=np.float32)
    if w0.shape!=(432,) or not np.isfinite(w0).all():
        raise ValueError("W0 must be 432 finite input, row-major recurrent and readout weights")
    if method not in METHODS:
        raise ValueError(method)
    virtuals = np.stack([virtual(w0,g,method in ("J","K")) for g in design(method)])
    with np.load(ROOT/"advice.npz") as f:
        p = mpredict(w0.astype(float)[None],virtuals.astype(float).mean(0)[None],f["weight"+method])[0]
        result = dict(ages=np.array(AGES),weights=p[:,0],increment=p[:,1],virtual=virtuals)
        if x is not None:
            x = np.asarray(x,float)
            if x.ndim!=2 or x.shape[1]!=10 or not np.isfinite(x).all():
                raise ValueError("expected a finite array with 10 columns")
            sim = observe(virtuals,x)[0]
            td = observe(f["target"],x)[0]
            dev = [observe(f["grid"+k],x)[0] for k in METHODS[method]]
            out = []
            for j in range(len(AGES)):
                base = prior(td[:,j],x,f["mix"][j])
                out.append(probabilities(list(sim[:,j]),[d[:,j] for d in dev],base,f["mix"+method][j]))
            result["prob"] = np.array(out,np.float32)
            result["choice"] = result["prob"].argmax(-1)
            result["path_choice"] = sim.argmax(-1)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial")
    p.add_argument("output")
    p.add_argument("--method",choices=tuple(METHODS),default="E")
    p.add_argument("--queries")
    a = p.parse_args()
    t = time.process_time()
    np.savez_compressed(a.output,**forecast(np.load(a.initial),np.load(a.queries) if a.queries else None,a.method))
    print("standalone elapsed CPU",time.process_time()-t,stats())
