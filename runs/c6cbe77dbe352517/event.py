"""Exploratory localization at the one input that differs between suffixes."""
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from assay import Tally, archive
from features import Frame
from phase import ANGLE, K, angle_matrix, delta, forward, length, matched, run_net, unpack
from report import bootstrap, ci

ROOT=Path(__file__).resolve().parent


def make_cases(n,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,K))
    a,b=np.argsort(-x,axis=1).T[:2]
    m,s=ndtr(-np.sort(-x,axis=1)[:,:2]).T
    suffix=ndtri(rng.random((n,3))*s[:,None])
    values=ndtri(np.column_stack([rng.uniform(m,1),rng.uniform(0,s),rng.uniform(m,1),rng.uniform(0,s)]))
    return x,a,b,suffix,values


def replace(d,other,rng):
    # In whitened coordinates match increment norm and distance to the original increment.
    v=np.where(length(other)>1e-14,matched(other,d),d)
    axis=d/length(d).clip(min=1e-30)
    keep=axis*(axis*v).sum(1,keepdims=True)
    z=rng.normal(size=d.shape)
    z-=axis*(z*axis).sum(1,keepdims=True)
    sham=keep+matched(z,v-keep)
    err=max(abs(length(v)-length(sham)).max(),abs(length(v-d)-length(sham-d)).max())
    assert err<1e-8
    return v,sham,err


def sample(w,calibration,data,rng):
    g=Frame(w,calibration,1873300)
    x,a,b,suffix,values=data
    start=forward(w,x)
    q=g.read(start)
    tally=Tally()
    worst=0.
    aa,R,O=w
    for d in (1,-1):
        rollout=np.roll(x,d,axis=1)
        real=forward(w,rollout)
        mapped=g.write(q+delta(q,g.V,np.kron(np.eye(2),angle_matrix(ANGLE*d))))
        for src,edited in (("real",real),("rank",mapped)):
            for j in range(3):
                prior=[forward(w,suffix[:,:j],z) for z in (start,edited)]
                post=[]
                for v in values.T:
                    h0,h1=[np.maximum(t@R.T+v[:,None]*aa,0) for t in prior]
                    post.append((h0,h1,(h1-h0)@g.white.T))
                # The event can only enlarge the absolute increment on positive-input units.
                raw=[abs(row[1]-row[0]) for row in post[:2]]
                assert ((raw[0]-raw[1])*np.sign(aa)>-1e-10).all()
                def choice(z):
                    return (forward(w,suffix[:,j+1:],z)@O.T).argmax(1)
                base=[choice(p[1]) for p in post[:2]]
                for r,letter in enumerate(("H","L")):
                    h0,h1,D=post[r]
                    trans=post[1-r][2]
                    same=post[2+r][2]
                    c,other=base[r],base[1-r]
                    y,alt=((a+d)%K,(b+d)%K) if r==0 else ((b+d)%K,(a+d)%K)
                    name=f"{src}/{letter}/{j+8}"
                    ok=c==y
                    tally.rate(name+"/before",ok)
                    tally.rate(name+"/zero",length(D)<1e-14)
                    if src=="real":
                        natural=suffix.copy()
                        natural[:,j]=values[:,r]
                        np.testing.assert_array_equal(c,run_net(w,np.hstack([rollout,natural])))
                    new,sham,err=replace(D,trans,rng)
                    worst=max(worst,err)
                    for key,dx in (("cross",trans),("unit",new),("sham",sham),("same",same),("clip",new)):
                        state=h0+dx@g.unwhite.T
                        if key=="clip":
                            state=state.clip(min=0)
                        pred=choice(state)
                        path=name+"/"+key
                        tally.rate(path+"/hit",pred==alt,ok)
                        tally.rate(path+"/change",pred!=c,ok)
                        tally.rate(path+"/wrong",pred==other,(other!=alt)&(c!=other))
                        tally.rate(path+"/match",pred==c)
                        tally.rate(path+"/negative",(state < -1e-10).any(1))
    return tally,worst


if __name__=="__main__":
    dev="--dev" in sys.argv
    n=5 if dev else 80
    data=make_cases(4096,1879751 if dev else 1875200)
    cal=np.random.default_rng(1879200 if dev else 1871000).normal(size=(32768,10))
    if not dev:
        weights=np.load(ROOT/"ordinary.npz")
    stats=[]
    error=0.
    for i in range(n):
        w=archive(i,16384) if dev else unpack(weights[str(1860000+i)][2].astype(float))
        tally,err=sample(w,cal,data,np.random.default_rng((1879760 if dev else 1875300)+i))
        stats.append(list(tally.values()))
        error=max(error,err)
    v=bootstrap(list(tally),np.array(stats)[:,None])
    print("Event replacement on distinct moved destinations; max sham chord and norm discrepancy",error)
    print("Source branch event nativeCorrect zeroIncrement. Hit and change conditional on nativeCorrect.")
    print("Swap hitOtherTarget change hitOtherBranchWrongWhenDisagree preserved negative")
    for src in ("real","rank"):
        for letter in ("H","L"):
            for j in range(8,11):
                path=f"{src}/{letter}/{j}/"
                print(path,ci(v[path+"before"]),ci(v[path+"zero"]))
                for key in ("cross","unit","sham","same","clip"):
                    print(key,*(ci(v[path+key+"/"+metric]) for metric in ("hit","change","wrong","match","negative")))
                print("unit hit gain vs sham",ci(v[path+"unit/hit"]-v[path+"sham/hit"]))
