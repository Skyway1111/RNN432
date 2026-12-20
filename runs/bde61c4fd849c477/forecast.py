"""Seal independent prerelease forecasts separately from scheduled measurements."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
from study import HERE,elapsed,cost,save,load,digest
from probe import prerelease, release_checks

def one(i):
    a=elapsed()
    z=load(HERE/".tmp"/f"prefix{i}.npz")
    assert i==z["i"]
    p=prerelease(i,z["states"][-1])
    release_checks(p)
    p["pretime"]=elapsed()-a
    save(HERE/".tmp"/f"pre{i}.npz",**p)
    sig=np.concatenate([p[f].ravel() for f in ("sc","quart","mixedfit","factors","out")])
    return i,digest(sig),p["pretime"]

if __name__=="__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for rec in pool.map(one,range(int(sys.argv[2]),int(sys.argv[3]))):
            print("forecast",*rec,flush=True)
    cost()
