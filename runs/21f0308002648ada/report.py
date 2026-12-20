"""Start-paired inference. Scales share learners, perturbation directions and histories."""
import sys
from functools import lru_cache

import numpy as np

from common import ROOT, SCALES
from probe import FIELDS
from radius import FC, HITS, RULES

np.set_printoptions(precision=6,suppress=True,linewidth=160)


def panel(kind, n=192):
    rows = []
    for i in range(0,n,48):
        with np.load(ROOT/f"{kind}{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            np.testing.assert_array_equal(z["fields"],FIELDS)
            if i == 0:
                names = list(z["names"])
            assert list(z["names"]) == names
            rows.append(z["counts"])
    raw = np.concatenate(rows)
    assert raw.shape[:3] == (n,2,3)
    for k in ("k","slot","f","sign","width","gap25","gap45","q5","lag","leader","group"):
        ix = [j for j,r in enumerate(names) if r.startswith(k) and r[len(k):].isdigit()]
        np.testing.assert_array_equal(raw[...,0,:],raw[...,ix,:].sum(-2))
    return raw,names


def read_radius(key=5432000):
    data, flips = [], []
    for i in range(0,192,48):
        with np.load(ROOT/f"radius{key}_{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            for k, v in zip(("fc","hits","rules"),(FC,HITS,RULES)):
                np.testing.assert_array_equal(z[k],v)
            data.append(z["risk"]/z["n"])
            flips.append(z["flips"])
    return np.concatenate(data),np.concatenate(flips)


def fields(data):
    a = {k:data[...,i] for i,k in enumerate(FIELDS)}
    for key in FIELDS:
        if key.startswith(("abs","shap","canceled")):
            a[key] = a[key]/2
    a["gross"] = a["fix"]+a["loss"]
    a["left5"] = a["delta"]-a["v5"]
    a["leftE"] = a["delta"]-a["vetoE"]
    return a


@lru_cache(maxsize=2)
def resample(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),20000)/n


def boot(x,seed):
    return (resample(len(x),seed) @ x.reshape(len(x),-1)).reshape(-1,*x.shape[1:])


def bands(x, seed, label, thresholds=True, joint=True):
    data = np.stack(list(x.values()),1)
    effect = data.mean(0)
    draws = boot(data,seed)
    se = draws.std(0,ddof=1)
    if joint:
        q = np.quantile((abs(draws-effect)/np.where(se==0,1,se)).reshape(len(draws),-1).max(1),.95)
        low, high = effect-q*se, effect+q*se
        print(label,"simultaneous 95% max-t",round(q,4),"tests",effect.size)
    else:
        low, high = np.quantile(draws,[.025,.975],axis=0)
        print(label,"pointwise 95%")
    for name,mid,lo,hi in zip(x,effect,low,high):
        print(f"{name:24}", "  ".join(f"{m: .6f} [{l: .6f},{h: .6f}]"+
                 ((" +" if l>0 else " -" if h<0 else " ?") if thresholds else "")
                 for m,l,h in zip(np.atleast_1d(mid),np.atleast_1d(lo),np.atleast_1d(hi))))


def ratio(x, y, seed=5438001):
    xx, yy = np.broadcast_arrays(x,y)
    a, b = boot(xx,seed),boot(yy,seed)
    with np.errstate(divide="ignore",invalid="ignore"):
        r = a/b
    return np.stack([xx.mean(0)/yy.mean(0),*np.nanquantile(r,[.025,.975],axis=0)],-1)


def contrasts(raw,names,risk):
    s = raw.sum(1)[:,:2]
    a = fields(1000*s[:,:,0]/s[:,:,0,:1])
    k1 = fields(1000*s[:,:,names.index("k1")]/s[:,:,0,:1])
    d, v = a["delta"],a["v5"]
    tests = {
        "P1 Delta - .250":d-.25, "P2 V5 - .50 Delta":v-.50*d,
        "P2 V5 - V6 - .120":v-a["v6"]-.12,
        "P3 V5 - V4":v-a["v4"], "P3 V5 - Vtime":v-a["time"], "P3 V5 - Vscore":v-a["score"],
        "P4 Sh5 - .50 Delta":a["shap5"]-.50*d, "P4 .35 gross - Sh5":.35*a["gross"]-a["abs5"],
        "P5 K=1 V5":k1["v5"], "P5 order - .30 Delta":a["order"]-.30*d,
    }
    if risk is not None:
        b,e = np.split(1000*risk[:,:,0,4:],2,axis=2)
        j = RULES.index("secant")
        tests.update({"P6 .75 Gauss - line":.75*e[:,:,RULES.index("gauss")]-e[:,:,j],
                      "P6 anti - line":e[:,:,RULES.index("anti")]-e[:,:,j],
                      "P6 .50 Delta - bias":.5*d-b[:,:,j],"P6 .50 Delta + bias":.5*d+b[:,:,j]})
    bands(tests,5438000,"P1-6 thresholds x1000 each scale .002 .004")


def summ(raw, names, label, detail=True):
    print("\n",label,"starts",len(raw),"scales",SCALES,"each row",raw[0,:,0,0,0].sum())
    s = raw.sum(1)
    a = fields(s[:,:,0])
    print("Raw counts, Shapley columns in units of decisions")
    for k,x in a.items():
        print(f"{k:17}",x.sum(0))
    v = fields(1000*s[:,:,0]/s[:,:,0,:1])
    sel = "delta v5 left5 vetoE leftE post5 postE shap5 gross iso5 isoV5 iso6 isoV6 order orderV v4 v6 time score best v13".split()
    bands({k:v[k] for k in sel},5438002,label+" x1000",False)
    for key in ("v5","post5","postE","vetoE","shap5","order","abs5","absE","grossV5"):
        den = "gross" if key in ("abs5","absE","grossV5") else "delta"
        print("pointwise",key,"/",den,ratio(a[key],a[den]).round(5).tolist())
    for key in ("delta","v5","shap5","left5","order","iso5"):
        z = v[key]
        print(key,"positive starts",(z>0).sum(0),"zero",(z==0).sum(0),"start q10/50/90",np.quantile(z,[.1,.5,.9],axis=0).T.ravel())
    h = fields(1000*raw[:,:,:,0]/raw[:,:,:,0,:1])
    print("Cross-half second moments, residual MSE ratios vs original bias; negative estimates possible")
    def squared(w):
        return w[:,0]*w[:,1]
    base = squared(h["delta"])
    print("Delta cross mean",base.mean(0),"halves average",h["delta"].mean(0))
    for key in ("v5","vetoE","best","v4","score","v6","time","shap5","order"):
        v0 = h["delta"]-h[key] if key!="order" else h["order"]
        print(key,"residual / base pointwise",ratio(squared(v0),base).round(4).tolist())
    print("Counts pooled and within-stratum means ×1000 in each scale; last columns correct-switch cost")
    cols = "delta v5 left5 shap5 vetoE order fix loss iso5 iso6".split()
    print("stratum", "count", " / ".join(cols))
    sums = s.sum(0)
    for ix,name in enumerate(names):
        if not detail and ix>=8:
            break
        p = fields(1000*sums[:,ix]/sums[:,ix,:1])
        print(f"{name:10} {int(sums[0,ix,0]):9}"," | ".join(" ".join(f"{p[k][j]:.4f}" for k in cols) for j in range(3)))


def ray_summary(risk, flips):
    print("\nRadial conditional estimates. Mean signed error and cross-reference MSE x1000 per iid history.")
    jg = RULES.index("gauss")
    for r, group in enumerate(("K>=1","K=1","K>1")):
        x = risk[:,:,r]
        print(group,"mass, raw, redraw, conditional variance",x.mean(0)[:,:4])
        b, loss = np.split(x[:,:,4:]*1000,2,axis=2)
        for j,k in enumerate(RULES):
            print(k,"bias",b[:,:,j].mean(0),"MSE",loss[:,:,j].mean(0),
                  "vs Gauss ratio+pointwise",ratio(loss[:,:,j],loss[:,:,jg]).round(5).tolist())
        for i,name in enumerate(FC):
            a = dict(zip(HITS,np.moveaxis(flips[:,:,r,i].sum(0),-1,0)))
            print(group,name,"gross",a["gross"],"pred",a["predicted"],"TP",a["signedTP"],
                  "directional F1",2*a["signedTP"]/(a["gross"]+a["predicted"]))


def report():
    raw,names = panel("open")
    risk,flips = read_radius()
    contrasts(raw,names,risk)
    summ(raw,names,"ordinary")
    ray_summary(risk,flips)
    raw,names = panel("transfer")
    s = raw.sum(1)
    v = fields(1000*s[:,:,0]/s[:,:,0,:1])
    d = v["delta"]
    bands({"Delta":d, "V5 - .5 Delta":v["v5"]-.5*d},5438003,"New training, transfer x1000 .002/.004/clean")
    summ(raw,names,"fresh")


if __name__=="__main__":
    if len(sys.argv)==1:
        report()
    else:
        kind = sys.argv[1]
        raw,names = panel(kind)
        summ(raw,names,kind,False)
