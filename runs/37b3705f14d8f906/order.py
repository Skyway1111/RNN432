"""How much of a triple lesson's signed decision response uses all three slots?"""
import sys

import numpy as np
from scipy.linalg import solve

from base import DEN, answer, center, dot, normal, read, seed, write
from flow import matrices
from lesson import triple
from predict import NAMES
from score import COUNT, Target, comparison, forward, plusminus, scores, split, types

I,J = np.triu_indices(10,1)
IJ = np.stack(np.triu_indices(8,1),axis=1)
SIGNS = np.where(np.arange(8)[:,None] & (1 << np.arange(3)),1.,-1.)
CHI = SIGNS.prod(1)
FIT = 32768
CUBES = 2048
WIDTH = (20,380,470)
KIND = ("one","pair","cap")


def features(x):
    """Signed minima, close competitors, relative hinges and a capped crowd term."""
    p,m = np.maximum(x,0),np.maximum(-x,0)
    parts = [p,m]+[np.minimum(a[:,I],b[:,J]) for a,b in ((p,p),(m,m),(p,m),(m,p))]
    q = np.clip(5*(p[:,None,:]/np.where(p>0,p,1.)[:,:,None]-.9),0,1)
    q *= (p>0)[:,:,None]
    diag = np.arange(10)
    q[:,diag,diag] = 0
    a,b = np.r_[I,J],np.r_[J,I]
    f = p[:,a]*q[:,a,b]
    parts.extend([f,np.minimum(p[:,a],.5*p[:,b]),f*np.minimum(q.sum(2)[:,a]-q[:,a,b],1)])
    return np.concatenate(parts,axis=1)


def model(i):
    pred = read("matched2_",i)
    w = pred["w"][-1,0]
    d = pred["d"][-1,NAMES.index("smooth")]
    return w,plusminus(w,d)


def fit(i):
    w,forecast = model(i)
    x = normal(seed(i,7),FIT)
    gram = np.zeros((WIDTH[-1],WIDTH[-1]))
    cross = np.zeros((WIDTH[-1],10))
    for j in range(0,FIT,2048):
        rows = x[j:j+2048]
        f = features(rows)
        y = center(split(scores(forecast,rows))[1])
        gram += f.T@f
        cross += f.T@y
    gram += .0001*np.diag(np.diag(gram))
    params = {name:solve(gram[:d,:d],cross[:d],assume_a="pos") for name,d in zip(KIND,WIDTH)}
    write("fit",i,**params)


def substitute(d,c):
    return d-8*c


def mixed(rows):
    z = rows.reshape(-1,8,rows.shape[-1])
    coeff = np.einsum("i,nid->nd",CHI/8,z)
    return (CHI[None,:,None]*coeff[:,None]).reshape(rows.shape)


def cubes(i):
    rng = np.random.default_rng(seed(i,6))
    x = rng.standard_normal((CUBES,10))
    ij = IJ[rng.integers(len(IJ),size=CUBES)]
    index = np.column_stack([ij,np.full(CUBES,8)])
    old = rng.standard_normal((CUBES,3))
    out = np.repeat(x[:,None],8,axis=1)
    for k in range(8):
        r = np.arange(CUBES)[:,None]
        out[r,k,index] = np.where(SIGNS[k]>0,x[r,index],old)
    return out.reshape(-1,10)


def pass_to_last(w,x):
    a,r,o = matrices(w)
    h = np.zeros((len(x),16))
    for token in x[:,:9].T:
        h = np.maximum(h@r.T+token[:,None]*a,0.)
    s = h@r.T+x[:,9:]*a
    c = mixed(s)
    return [np.maximum(v,0.)@o.T for v in (s,s-c,substitute(s,c))]


def projection(x,params):
    out = {k:[] for k in KIND}
    for j in range(0,len(x),2048):
        f = features(x[j:j+2048])
        for name,w in params.items():
            out[name].append(f[:,:len(w)]@w)
    return {k:np.concatenate(v) for k,v in out.items()}


def energy(c,d):
    return np.array([dot(d,d).mean(),dot(c,c).mean(),dot(c,d).mean()])


def study(i):
    stats = {}
    base,forecast = model(i)
    truth = read("trial2_",i)["states"][-1,0,:,0]
    params = read("fit",i)
    x = normal(seed(i,5),COUNT)
    zN = forward(base,x)
    obs = Target(scores(truth,x),answer(x))
    raw = split(scores(forecast,x))[1]
    methods = dict(projection(x,params),smooth=raw)
    T = triple(x)
    for name,d in methods.items():
        comparison(stats,"global/"+name,obs,plusminus(zN,d))
        comparison(stats,"given/"+name,obs,plusminus(obs.z,d))
        stats["global/"+name+"/align"] = dot(d,T).mean()/DEN
    stats["global/V/align"] = dot(obs.d,T).mean()/DEN
    x = cubes(i)
    y = answer(x)
    zN = forward(base,x)
    z,znew,z7 = np.stack([pass_to_last(w,x) for w in truth],axis=1)
    obs = Target(z,y)
    d = obs.d
    c = mixed(d)
    gate = mixed(center(split(znew)[1]))
    predicted = mixed(center(split(scores(forecast,x))[1]))
    lower = d-c
    p7 = substitute(d,c)
    actual = obs.event
    stats["mixed/power"] = energy(c,d)
    stats["mixed/gate"] = energy(gate,c)
    stats["mixed/predict"] = energy(predicted,c)
    variants = dict(drop=lower,new=lower+gate,relay=d-gate,negative=lower-gate,
                    forecast=lower+predicted,flip=lower-predicted,
                    P7=p7,gate7=split(z7)[1],smooth7=p7+8*predicted,wrong7=p7-8*predicted)
    for name,v in variants.items():
        comparison(stats,"local/"+name,obs,plusminus(obs.z,v))
    # These two completions use no midpoint, holding out each entire corner.
    comparison(stats,"local/P7raw",obs,z-8*np.stack([mixed(a) for a in z]))
    comparison(stats,"local/gate7raw",obs,z7)
    old = zN.argmax(1)
    conflict = old!=substitute(zN,mixed(zN)).argmax(1)
    drop = plusminus(obs.z,lower).argmax(2)
    lost = actual & (drop!=obs.c).any(0)
    fixed = (plusminus(obs.z,lower+predicted).argmax(2)==obs.c).all(0)
    stats["local/overlap"] = np.stack([np.r_[sel.sum(),actual[:,sel].sum(1),lost[:,sel].sum(1),
                                                  (lost&fixed)[:,sel].sum(1)]
                                          for sel in (np.ones(len(x),bool),conflict,conflict&(old!=y))])
    projections = projection(x,params)
    stats["basis/check"] = np.array([np.max(abs(mixed(projections[k]))) for k in KIND])
    assert max(stats["basis/check"][:2])<1e-11
    comparison(stats,"local/cap7",obs,plusminus(obs.z,p7+8*mixed(projections["cap"])))
    write("order",i,**stats)
    if i<0:
        print("power",stats["mixed/power"],"marginal",stats["local/overlap"])
        for k,v in stats.items():
            if k.endswith("/count"):
                print(k,"F1",np.round(v[0,:2]/v[1,:2],4),"recall",np.round(.5*v[0,:2]/v[3,:2],4))


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        if sys.argv[1] in ("fit","dev"):
            fit(i)
        if sys.argv[1] in ("score","dev"):
            study(i)
