"""Exploratory equal-row forecasts from the history of the two half-sized paths."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

from fit import project
from panels import EYE,observe,panels
from paths import ROOT,TMP,load,put,stats
from score import cov,group,read,risk,split

ARMS = {"history":range(8),"late":(6,7),"soft":(0,2,4,6)}
T = (2,3,4,5)


def codes(x):
    y = x.argsort(1)
    return y[:,-2],10*y[:,-1]+y[:,-2]


def fns(a,b):
    for j in T:
        za,zb = a[:,j],b[:,j]
        yield .5*(softmax(za,axis=-1).astype(float)+softmax(zb,axis=-1))
        ia,ib = za.argmax(-1),zb.argmax(-1)
        yield EYE[ia]*(ia==ib)[...,None]


def gram(x):
    a = np.stack(x).reshape(len(x),-1)
    return a@a.T


def fit():
    x = panels("dev")
    z = [observe(load("dev"+k),x)[0] for k in "AB"]
    y = EYE[observe(load("dev1")[:,-1],x)[0].argmax(-1)]
    f = [v-v.mean(0) for v in (*fns(*z),y)]
    p = [gram([g.sum(1)/np.sqrt(len(x)) for g in f])]
    for c in codes(x):
        p.append(gram([group(g,c) for g in f]))
    p.append(gram(f))
    parts = np.diff(np.stack(p),axis=0,prepend=0.)
    assert (np.linalg.eigvalsh(parts)>-1.e-7).all()
    out = {}
    for arm,ids in ARMS.items():
        b = np.zeros((4,8))
        for k,g in enumerate(parts):
            h = g[np.ix_(ids,ids)]
            b[k,list(ids)] = np.linalg.solve(h+.5*np.diag(h.diagonal()),g[list(ids),-1])
        out[arm] = b
        print(arm,"development coefficients",b)
    np.savez(ROOT/"history-fit.npz",**out)
    return out


def apply(v,labels):
    # Pooled query covariates, no target. Return compact representations of three projections.
    yield v.mean(1,keepdims=True),None
    for c in labels:
        unique,inv,count = np.unique(c,return_inverse=True,return_counts=True)
        yield group(v,c)/np.sqrt(count[None,:,None]),inv


def forecast():
    pars = fit()
    x = load("query")
    pop = [observe(load("dev"+k),x)[0] for k in "AB"]
    test = [read("scores"+k) for k in "AB"]
    base = load("base")[-1]
    out = {k:np.zeros_like(test[0][:,-1],dtype=float) for k in ARMS}
    for j,(raw,dev) in enumerate(zip(fns(*test),fns(*pop))):
        z = raw-dev.mean(0)
        compact = list(apply(z,codes(x)))
        for arm,ids in ARMS.items():
            if j not in ids:
                continue
            b = pars[arm][:,j]
            out[arm] += b[3]*z
            for k,(p,inv) in enumerate(compact):
                value = (b[k]-b[k+1])*p
                out[arm] += value if inv is None else value[:,inv]
    for arm,v in out.items():
        put("extra-"+arm,project(base+v).astype(np.float32))
    put("extra-half",(.5*(base+read("lawE")[:,-1])).astype(np.float32))
    digest = hashlib.sha256()
    for file in [ROOT/"history.py",ROOT/"history-fit.npz",*sorted(TMP.glob("extra-*.npy"))]:
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    print("supplement seal",digest.hexdigest(),stats())


def score():
    q = load("query")
    a,b = [EYE[load("choice"+k)[:,-1]] for k in "12"]
    m = {}
    for tag in (*ARMS,"half","E"):
        p = (read("lawE")[:,-1] if tag=="E" else read("extra-"+tag)).astype(float)
        m["risk"+tag] = risk(p,a,b)/len(q)
        m["parts"+tag] = split(p,a+b-p,codes(q))
        m["I"+tag] = cov(p,a+b-p)/len(q)
        m["match"+tag] = ((p.argmax(2)[...,None]==np.stack([a.argmax(2),b.argmax(2)],-1))).mean((1,2))
    for j in T:
        f,g = [EYE[read("choice"+k)[:,j]] for k in "AB"]
        m["within"+str(j)] = cov(f,g)/len(q)
        m["transfer"+str(j)] = .25*cov(f+g,a+b)/len(q)
    v = dict(np.load(ROOT/"metrics.npz"))
    np.testing.assert_allclose(v["IE"][:,-1],m["IE"],atol=1.e-12)
    np.savez_compressed(ROOT/"history-stats.npz",**m)
    print("supplement scored",stats())


if __name__=="__main__":
    forecast() if sys.argv[1]=="forecast" else score()
