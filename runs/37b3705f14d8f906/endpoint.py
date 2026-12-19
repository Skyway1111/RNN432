"""Separate forward gate crossings from training derivatives and certify examples."""
import sys

import numpy as np

from base import ROOT, answer, digest, normal, read, seed
from flow import matrices
from order import model
from report import CI, N
from score import SHORT, Target, comparison, forward, plusminus, scores, split
from trial import ARMS

FILE = ROOT/"endpoint.npz"
PATHS = ("a","R10","R1-9","gate1-9","gate10","O")


def components(w,x,z):
    _,rm,om = matrices(w.mean(0))
    da,dr,do = matrices(split(w)[1])
    hidden = np.zeros((2,len(x),16))
    parts = np.zeros((5,len(x),16))
    a,r,_ = map(np.stack,zip(*(matrices(u) for u in w)))
    worst = 0.
    for t,v in enumerate(x.T,1):
        h = np.maximum(hidden@r.transpose(0,2,1)+v[None,:,None]*a[:,None],0.)
        shared = (h[0]>0)&(h[1]>0)
        parts = parts@rm.T
        parts[0] += v[:,None]*da
        parts[1 if t==10 else 2] += hidden.mean(0)@dr.T
        parts *= shared
        dh = split(h)[1]
        parts[4 if t==10 else 3] += dh*~shared
        hidden = h
        worst = max(worst,abs(parts.sum(0)-dh).max())
    out = np.concatenate((parts@om.T,(hidden.mean(0)@do.T)[None]))
    worst = max(worst,abs(out.sum(0)-split(z)[1]).max())
    assert worst<1e-10
    return out,worst


def integers(v):
    pairs = [float(z).as_integer_ratio() for z in v]
    scale = max(b for _,b in pairs)
    return np.array([a*(scale//b) for a,b in pairs],object),scale


def exact(w,x):
    W,b = integers(w)
    X,c = integers(x)
    r = W[16:272].reshape(16,16)
    h = np.zeros(16,object)
    power = 1
    for v in X:
        h = np.maximum(r@h+v*power*W[:16],0)
        power *= b
    z = W[272:].reshape(10,16)@h
    top,second = sorted(z,reverse=True)[:2]
    assert top>second
    return z.argmax(),(top-second)/(power*b*c)


def evaluate(i):
    x = normal(seed(i,5),SHORT)
    y = answer(x)
    states = read("trial2_",i)["states"][-1,:,:,0]
    w = states[ARMS.index("V")]
    n,h = model(i)
    z,zhat = scores(w,x),scores(h,x)
    obs = Target(z,y)
    clamp = Target(scores(states[ARMS.index("M")],x),y)
    stats = {}
    comparison(stats,"full",obs,zhat)
    comparison(stats,"backward",clamp,zhat)
    rows = np.arange(len(x))
    p,m = obs.c
    for k,weights,logits,mid in (("obs",w,z,obs.z),("pred",h,zhat,forward(n,x))):
        contrib,stats[k+"/errorMax"] = components(weights,x,logits)
        gap = contrib[:,rows,p]-contrib[:,rows,m]
        stats[k+"/margin"] = gap@obs.event[:2].T
        stable = contrib[[0,1,2,5]].sum(0)
        comparison(stats,k+"/stable",obs,plusminus(mid,stable))
        comparison(stats,k+"/both",obs,plusminus(mid,contrib.sum(0)))
    assert (stats["obs/margin"].sum(0)>=0).all()
    guesses = zhat.argmax(-1)
    hit = (guesses==obs.c).all(0)
    cases = np.full((2,7),-1.)
    for j,kind in enumerate(("hit","miss")):
        selected = np.flatnonzero(obs.event[1]&(hit==(j==0)))
        if len(selected):
            row = selected[0]
            labels,gaps = zip(*(exact(v,x[row]) for v in np.concatenate((w,h))))
            assert np.array_equal(labels,np.r_[obs.c[:,row],guesses[:,row]])
            cases[j] = np.r_[row,y[row],labels,min(gaps)]
        print("exact",kind,i,seed(i,5),*(int(v) for v in cases[j,:6]),cases[j,-1])
    stats["cases"] = cases
    return stats


def report(a,dev):
    c = CI(len(a["cases"]),dev)
    L,U = c.line,c.ratio
    print("illustrative exact examples. start seed row Y actual+ actual- predicted+ predicted- min gap. zero-based")
    print("unavailable hit/miss",np.sum(a["cases"][:,:,0]<0,0))
    print("forward closure max",max(a[k+"/errorMax"].max() for k in ("obs","pred")))
    for j,kind in enumerate(("all","wrong")):
        for k in ("obs","pred"):
            margin = a[k+"/margin"][:,:,j]
            total = margin.sum(1)
            for h,path in enumerate(PATHS):
                L(kind+" "+k+" fraction "+path,U(margin[:,h],total))
            L(kind+" "+k+" fraction gates",U(margin[:,3:5].sum(1),total))
        def f1(key):
            x = a[key+"/count"][:,:,j]
            return L(kind+" "+key+" F1",U(x[:,0],x[:,1]))
        f1("obs/both")
        f1("obs/stable")
        drop = f1("pred/both")-f1("pred/stable")
        gain = f1("backward")-f1("full")
        L(kind+" forward cost",drop)
        L(kind+" training gain",gain)
        L(kind+" training gain - forward cost",gain-drop)


if __name__=="__main__":
    mode = sys.argv[1]
    assert mode in ("dev","audit","collect","recount")
    ids = [-13] if mode=="dev" else [0] if mode=="audit" else range(N)
    data = [evaluate(i) for i in ids]
    arrays = {k:np.array([r[k] for r in data]) for k in data[0]}
    print("endpoint",len(data),digest(arrays))
    if mode!="dev":
        if mode=="collect" and not FILE.exists():
            np.savez_compressed(FILE,**arrays)
        with np.load(FILE) as f:
            assert set(arrays)==set(f.files)
            for k,val in arrays.items():
                np.testing.assert_array_equal(val,f[k][:len(data)])
    if mode!="audit":
        report(arrays,mode=="dev")
