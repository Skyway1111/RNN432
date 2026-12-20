"""Exploratory transfer to 64 new initializations and two new scrambles."""
import hashlib
import sys
import numpy as np

import paths
from paths import ROOT,BASE,TMP,virtual,weights,stats
from panels import observe
from controls import early
from variance import design,run
from targets import train
from score import square

IDS = range(100,164)
METHODS = ("V","H","E","U","J","C")
FILE = TMP/"transfer-forecast.npz"


def predict():
    paths.BASE = BASE+300
    g = paths.grids(4096)
    paths.BASE = BASE
    n = design()
    w = weights(IDS)
    out = dict(init=w,x=np.random.default_rng(BASE+6006).standard_normal((4096,10)))
    for name in METHODS:
        keys = "AB" if name in "VHE" else ("U" if name=="J" else name)
        arrays = []
        for key in keys:
            grid = g[key]
            def simulate(v):
                if name=="V":
                    return run(v,grid,n)
                if name=="H":
                    return early(v,grid,1)[0]
                return virtual(v,grid,correct=name=="J")
            arrays.append(np.stack([simulate(v) for v in w]))
        out[name] = np.stack(arrays)
        assert np.isfinite(out[name]).all()
        print(name,out[name].shape,paths.sha(out[name]),stats())
    np.savez(FILE,**out)
    print("transfer forecasts",hashlib.sha256(FILE.read_bytes()).hexdigest(),stats())


def score():
    f = dict(np.load(FILE))
    target = []
    for j,i in enumerate(IDS):
        target.append(train(f["init"][j],BASE+1000+i,4096))
        if j%16==15:
            print("fresh",j+1,stats())
    y = np.stack(target)
    print("target W",paths.sha(y),stats())
    z = observe(y,f["x"])[0].argmax(-1)
    print("target decisions",paths.sha(z))
    def sse(p):
        return ((p-y.astype(float))**2).sum(-1)
    out = dict(frozen=sse(f["init"][:,None]),accuracy=(z==f["x"].argsort(1)[:,-2]).mean(-1))
    for name in METHODS:
        w = f[name]
        pred = observe(w,f["x"])[0].argmax(-1)
        out["sse"+name] = sse(w.mean(0,dtype=float))
        out["match"+name] = (pred==z).mean((0,-1))
        out["raw"+name] = (pred==f["x"].argsort(1)[:,-2]).mean((0,-1))
    np.savez_compressed(ROOT/"transfer.npz",**out)
    print("transfer measured",stats())


def report():
    d = dict(np.load(ROOT/"transfer.npz"))
    n = len(IDS)
    w = np.vstack([np.ones(n),np.random.default_rng(BASE+9001).multinomial(n,np.ones(n)/n,20000)])
    print("\nExploratory transfer, 64 new starts, one target per start, fresh independent scrambles and queries")
    print("Ages 1024,2048,4096. Target mean accuracy",d["accuracy"].mean(0))
    for k in METHODS:
        print(k,"W/frozen",d["sse"+k].mean(0)/d["frozen"].mean(0),"match",d["match"+k].mean(0),
              "task accuracy",d["raw"+k].mean(0))
    vals = {}
    for j,keys in [(0,"HU"),(2,"HJU")]:
        for k in keys:
            vals[f"{paths.AGES[j]} V/{k} W SSE"] = (w@d["sseV"][:,j])/(w@d["sse"+k][:,j])
    for k in "JUH":
        vals[f"4096 V-{k} path match"] = w@(d["matchV"][:,2]-d["match"+k][:,2])/n
    y = np.stack(list(vals.values()),-1)
    sd = y[1:].std(0,ddof=1)
    crit = np.quantile(np.max(abs(y[1:]-y[0])/sd,axis=1),.95)
    print("Separate family of 8 transfer contrasts, simultaneous max-standardized 95% bands. Critical",crit)
    for name,v,s in zip(vals,y[0],sd):
        print(f"{name:26} {v: .7f} [{v-crit*s:.7f},{v+crit*s:.7f}]")


if __name__=="__main__":
    {"forecast":predict,"score":score,"report":report}[sys.argv[1]]()
