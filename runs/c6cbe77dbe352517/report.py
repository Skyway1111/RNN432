"""Paired whole-start bootstrap. Ratios pool both panels, all arms and directions."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache"
REPS = 20000


def load(dev):
    raw = {}
    names = None
    for i in range(5 if dev else 80):
        with np.load(CACHE / (("dev" if dev else "fresh")+str(i)+".npz")) as data:
            if names is None:
                names = list(map(str,data["keys"]))
            assert np.array_equal(data["keys"],names)
            for step,counts in zip(data["steps"],data["counts"],strict=True):
                raw.setdefault(int(step),[]).append(counts)
    return names,{k:np.stack(v) for k,v in raw.items()}


def ratios(names,x):
    y = np.divide(x[...,0], x[...,1], out=np.full(x.shape[:-1],np.nan), where=x[...,1]>0)
    return dict(zip(names,y.T,strict=True))


def bootstrap(names,x):
    n = len(x)
    indices = np.random.default_rng(1878000).integers(n,size=(REPS,n))
    freq = np.stack([np.bincount(i,minlength=n) for i in indices]).astype(float)
    freq = np.vstack([np.ones(n),freq])
    pooled = x.sum(1)
    num = freq @ np.ascontiguousarray(pooled[:,:,0])
    den = freq @ np.ascontiguousarray(pooled[:,:,1])
    np.divide(num,den,out=num,where=den>0)
    num[den==0]=np.nan
    return dict(zip(names,num.T,strict=True))


def J(v,k="input"):
    return np.mean([v[f"J/{k}/{j}{j}"] for j in range(1,4)],0)


def effect(v):
    return v["map/A/H"]-v["map/B/H"]-v["map/A/L"]+v["map/B/L"]


def criteria(r):
    v,early,mid = r[16384],r[1024],r[4096]
    diag = J(v)
    off = np.mean([abs(v[f"J/input/{i}{j}"]) for i in range(1,4) for j in range(1,4) if i!=j],0)
    get = lambda arm,metric="recall":v["map/"+arm+"/"+metric]
    wave, rank = get("input"),get("rank")
    yield "P1 diagonal", diag, .065
    yield "P1 diagonal minus |off|",diag-off,.035
    yield "P1 vs sham",diag-J(v,"sham"),.04
    for k in range(1,4):
        yield f"P1 J{k}{k}",v[f"J/input/{k}{k}"],0
    yield "P1 originally wrong",v["J/input/wrong"],.03
    yield "P2 shifted changed",wave,.35
    yield "P2 vs reverse",wave-get("opposite"),.14
    yield "P2 vs best single",wave-np.max([get(f"single{k}") for k in range(1,4)],0),.10
    yield "P2 vs raw pair",wave-get("raw"),.10
    yield "P2 target wrong",get("input","error"),.20
    yield "P2 target wrong vs reverse",get("input","error")-get("opposite","error"),.06
    yield "P3 rank shifted changed",rank,.48
    yield "P3 vs P2",rank-wave,.15
    yield "P3 vs quadratic",rank-get("quadratic"),.035
    yield "P3 target wrong",get("rank","error"),.38
    yield "P3 wrong vs literal remap",get("rank","error")-get("copy","error"),.035
    yield "P3 P2 minus rank at 1024",early["map/input/recall"]-early["map/rank/recall"],0
    yield "P3 interaction",effect(v),.35
    yield "P3 interaction growth",effect(v)-effect(mid),.35
    joint = v["split/roles/distinct"]
    yield "P3 joint disjoint",joint,.07
    yield "P3 joint vs reverse",joint-v["split/reverse/distinct"],.05
    yield "P3 joint vs coherent",joint-np.maximum(v["split/bothA/distinct"],v["split/bothB/distinct"]),.045
    lag = v["lag/9/rank/lag"]
    yield "P4 lag",lag,.28
    yield "P4 lag vs absolute",lag-v["lag/9/rank/abs"],.17
    yield "P4 wrong lag vs absolute",v["lag/9/rank/lagErr"]-v["lag/9/rank/absErr"],.09
    phase = v["give/phase/error"]
    yield "P5 exact donor mistakes",phase,.30
    yield "P5 vs reverse",phase-v["give/reverse/error"],.12
    yield "P5 vs Haar",phase-v["give/haar/error"],.01
    yield "P5 full dose minus phase",v["give/fullDose/error"]-phase,.08


def ci(a):
    lo,hi = np.quantile(a[1:], [.025,.975])
    return f"{a[0]:.5f}[{lo:.5f},{hi:.5f}]"


def rows(v,group,fields):
    keys = list(dict.fromkeys(k.split("/")[1] for k in v if k.startswith(group+"/")))
    print(group," ".join(fields))
    for arm in keys:
        labels = [f"{group}/{arm}/{k}" for k in fields]
        if all(label in v for label in labels):
            print(arm, " ".join(ci(v[label]) for label in labels))


def detail(v):
    for prefix in ("native/","quarter/","shift/","donor/"):
        for k,a in v.items():
            if k.startswith(prefix):
                print(k,ci(a))
    print("signed frequency J1 J2 J3 mean onErrors")
    for arm in ("input","sham","clipped","head","readback","gaussian","half","max","second"):
        print(arm,*(ci(v[f"J/{arm}/{i}{i}"]) for i in range(1,4)),ci(J(v,arm)),ci(v[f"J/{arm}/wrong"]))
    for i in range(1,4):
        print("row",i,*(ci(v[f"J/input/{i}{j}"]) for j in range(1,4)))
        print("spacing",i,*(ci(v[f"spacing/{i}/{j}"]) for j in range(7)))
    metrics = "overall recall precision F1 same accuracy error both_wrong novel H L suffix".split()
    rows(v,"map",metrics)
    for name in ["input","rank","copy"]:
        print("wrap inside",name,ci(v["map/"+name+"/wrap"]),ci(v["map/"+name+"/inside"]))
    print("split native collision",ci(v["split/native"]),ci(v["split/collision"]))
    rows(v,"split","H L all distinct collide correct twoChanges".split())
    for cut in (7,8,9,10):
        print("lag",cut,"difference",ci(v[f"lag/{cut}/diff"]))
        for name in ("rank","input","copyLag","copyAbs","none"):
            fields="recall exact lag abs lagErr absErr lagCopy absCopy".split()
            if cut==7:
                fields=fields[:2]
            print(name,*(ci(v[f"lag/{cut}/{name}/{f}"]) for f in fields))
    print("lag longer shifts",ci(v["lag/shift2"]),ci(v["lag/shift3"]))
    rows(v,"give",metrics+["dose2"])


def per_model(names,x):
    cols = ["native/accuracy","map/input/recall","map/rank/recall","map/copy/recall",
            "map/rank/error","map/copy/error","split/roles/distinct","lag/9/rank/lag",
            "lag/9/rank/abs","give/phase/error","give/haar/error"]
    print("seed J AminusBinteraction"," ".join(cols),"(counts pooled across panels and signs)")
    raw = x.sum(1)
    v = ratios(names,raw)
    for i,(row,j,e) in enumerate(zip(raw,J(v),effect(v))):
        print(1860000+i if len(x)>5 else i,f"{j:.5f}",f"{e:.5f}",*(f"{a:.0f}/{b:.0f}" for a,b in row[[names.index(k) for k in cols]]))


def report(dev):
    names,raw = load(dev)
    print("development" if dev else "fresh","panels=2", "PCG64 1878000 paired percentile 95% starts", REPS)
    r = {k:bootstrap(names,x) for k,x in raw.items()}
    for threshold in [None,1]:
        if threshold is None:
            print("primary 16384 except noted. One-sided criteria require lower limit of pointwise two-sided interval strictly above cut.")
            source=r
        else:
            print("panel replication, point estimates")
            source={k:ratios(names,x.sum(0)) for k,x in raw.items()}
        for label,estimate,cut in criteria(source):
            if threshold is None:
                ok=np.quantile(estimate[1:],.025)>cut
                print(label,ci(estimate),">",cut,"pass" if ok else "MISS")
            else:
                print(label,*(f"{pt:.5f}" for pt in estimate))
    print("sample sizes and primary raw counts. Conditional on panels, grouped by training start.")
    for name,values in zip(names,raw[16384].sum(axis=(0,1))):
        if name in ("native/accuracy","native/tie","J/input/11","J/input/wrong","map/input/recall",
                    "map/rank/recall","map/rank/error","map/rank/novel","map/A/H","map/B/L","split/roles/distinct",
                    "split/roles/twoChanges","lag/9/rank/lag","lag/9/rank/lagErr","give/phase/recall",
                    "give/phase/error","give/phase/both_wrong","give/phase/precision","give/phase/F1"):
            print(name,*values)
    fields = ["native/accuracy","J/input/wrong","map/input/recall","map/rank/recall",
              "map/copy/recall","map/rank/error","map/copy/error","split/roles/distinct",
              "lag/9/rank/lag","lag/9/rank/abs","donor/change","give/phase/error","give/haar/error"]
    print("step N J interaction"," ".join(fields))
    for k,v in r.items():
        print(k,len(raw[k]),ci(J(v)),ci(effect(v)),*(ci(v[f]) for f in fields))
    detail(r[16384])
    per_model(names,raw[16384])


if __name__=="__main__":
    report("--dev" in sys.argv)
