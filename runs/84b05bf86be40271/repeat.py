"""Supplementary independent reference, using the archived uncollapsed forward pass."""
from importlib.util import module_from_spec, spec_from_file_location
from time import process_time
import sys

import numpy as np

from extension import COUNT, DEPTHS
from study import (CACHE, COPIES, LEVEL, NAMES, NREF, ROOT, SIGMA, digest, model_id, panel, read)


def legacy():
    spec = spec_from_file_location("uncollapsed",CACHE/"old"/"iid.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trial():
    from az.model import load,noisy
    from iid import classify
    old = legacy()
    x = np.random.default_rng(2155511).standard_normal((32768,10))
    for b,name in enumerate(NAMES):
        w = noisy(load(name),.004,1,2155520+b)[0]
        p,q,_ = old.labels(w,x)
        np.testing.assert_equal(classify(w,np.ascontiguousarray(x.T))[:2],np.stack([p,q]))
    print("Direct vs collapsed pilot",len(x)*6,"inputs identical")
    t = process_time()
    a = old.counts(w,2**20,2155512)
    assert a==old.counts(w,2**20,2155512)
    print("Dev 2^20 fresh twice",a,process_time()-t)


def observe():
    old = legacy()
    ws = [(g,b,j,w) for g in range(2) for b in range(6) for j,w in enumerate(panel(g,b)[:COUNT])]
    ids = np.array([model_id(w) for g,b,j,w in ws])
    np.testing.assert_equal(ids,read(ROOT/"extension.npz")["model"][:-6])
    hits = []
    for g,b,j,w in ws:
        hits.append(old.counts(w,NREF,[2144600,g,b,j]))
        if j==COUNT-1:
            print(g,NAMES[b],"CPU",process_time(),flush=True)
    data = dict(model=ids,hits=np.array(hits))
    np.savez_compressed(ROOT/"repeat.npz",**data)
    print("Repeat digest",digest(data))


def report():
    from score import bootstrap,bounds,show,fmt,totals
    p,o,a,b = [read(ROOT/f"{z}.npz") for z in ("forecast","observed","extension","repeat")]
    ids = np.arange(12*COPIES).reshape(12,COPIES)[:,:COUNT].ravel()
    np.testing.assert_equal(p["model"][ids],b["model"])
    np.testing.assert_equal(a["model"][:-6],b["model"])
    x = np.concatenate((p["forecast"][ids,-1:,:3,0],a["both"][:-6,:,:6:2]),axis=1)
    r0,_,_,_ = totals(o["hist"][ids])
    r1 = b["hits"]/NREF
    r = .5*(r0+r1)
    v = r*(1-r)*2*NREF/(2*NREF-1)
    k = LEVEL*np.array((256,*DEPTHS))//2880
    rng = np.random.default_rng(2144700)
    print("Repeat digest",digest(b),"additional 2^22 using uncollapsed reference, seed [2144600,g,b,j].")
    print("First",COUNT,"per base. 20000 PCG64(2144700) fixed-base resamples. New, old, lattice.")
    for g in range(2):
        sub = slice(6*g*COUNT,6*(g+1)*COUNT)
        f = x[sub]
        u = v[sub,None,None]
        z = (r0[sub]-r1[sub])/np.sqrt(2*v[sub]/NREF)
        print("sigma",SIGMA[g],"standardized reference disagreement mean/sd",z.mean(),z.std(ddof=1))
        error0 = f-r0[sub,None,None]
        error1 = f-r1[sub,None,None]
        repeat = r1[sub,None,None]
        inputs = dict(combined=(f-r[sub,None,None])**2-u/(2*NREF),denom=u/k[:,None],
                      fresh=error1**2-repeat*(1-repeat)/(NREF-1),cross=error0*error1)
        res = []
        for i in range(6):
            s = slice(i*COUNT,(i+1)*COUNT)
            res.append(bootstrap(rng,{name:y[s] for name,y in inputs.items()},COUNT))
        t = {name:np.mean([d[name] for d in res],axis=0) for name in inputs}
        c = bounds(t["combined"]/t["denom"])
        second = t["fresh"][0]/t["denom"][0]
        cross = t["cross"][0]/t["denom"][0]
        print("n, pooled reference corrected95, second reference only, residual product normalized to pooled iid risk")
        for j,n in enumerate((256,*DEPTHS)):
            print(n,*(show(z) for z in c[:,j].T),fmt(second[j]),fmt(cross[j]))


if __name__=="__main__":
    {"trial":trial,"observe":observe,"report":report}[sys.argv[1]]()
    print("Repeat CPU",process_time())
