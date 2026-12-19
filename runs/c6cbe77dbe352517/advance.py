"""Post hoc one-step timing check. Move a low eighth input to the front."""
from pathlib import Path
import sys

import numpy as np

from assay import archive, Tally
from features import Frame, swaps
from phase import K, ANGLE, F, forward, run_net, unpack
from repair import complex_pairs
from report import bootstrap, ci
from robust import within


def panel(seed):
    x=np.random.default_rng(seed).normal(size=(8192,10))
    x=x[x[:,K]<np.sort(x[:,:K],axis=1)[:,-2]]
    a,b=np.argsort(-x[:,:K],axis=1).T[:2]
    # A different prefix with the same ordered leader positions, no labels from the head.
    other=np.empty(len(x),int)
    key=a*K+b
    for k in np.unique(key):
        rows=np.flatnonzero(key==k)
        assert len(rows)>1
        other[rows]=np.roll(rows,1)
    moved=x.copy()
    moved[:,:8]=np.roll(x[:,:8],1,axis=1)
    return x,moved,other


def measure(w,g,p,rng):
    x,moved,other=p
    h=forward(w,x[:,:7])
    j=forward(w,x[:,7:8],h)
    before,after=g.read(h),g.read(j)
    basis=g.V
    t=Tally()
    shuffled=F.T@F[rng.permutation(7)]
    for role,u in [("A",basis[:,:6]),("B",basis[:,6:])]:
        for mode,U in [("lag",u),("shuffle",u@shuffled)]:
            z0,z1=[complex_pairs(q@U) for q in (before,after)]
            gap=np.angle(z1*z0.conj())
            target=np.cos(gap+ANGLE)
            t.rate(role+"/"+mode,target)
            if mode=="lag":
                t.rate(role+"/other",np.cos(np.angle(z1*z0[other].conj())+ANGLE))
                t.rate(role+"/none",np.cos(gap))
                t.rate(role+"/back",np.cos(gap-ANGLE))
                for k in range(3):
                    t.rate(role+f"/k{k+1}",target[:,k])
    star=run_net(w,moved)
    y=np.argsort(-moved,axis=1)[:,1]
    c=run_net(w,x)
    yp=np.argsort(-x,axis=1)[:,1]
    assert np.array_equal(y,np.where(yp<7,yp+1,yp))
    old=before-after
    d,amp,proj,rev=swaps(after,before,basis)
    role=sum(within(after,U,old,d@U) for U in (basis[:,:6],basis[:,6:]))
    dxs={"hold":d,"reverse":rev,"other":swaps(after,before[other],basis)[0],
         "radius":amp,"project":proj,"role":role,"full":old,
         "geodesic":within(after,np.eye(16),old,d),"clip":d}
    reads={"copy":np.where(c<8,(c+1)%8,c)}
    for name,dx in dxs.items():
        z=g.write(after+dx)
        if name=="clip":
            z=z.clip(min=0)
        reads[name]=(forward(w,x[:,8:],z)@w[2].T).argmax(1)
    zero=moved.copy()
    zero[:,0]=0.
    np.testing.assert_array_equal(reads["full"],run_net(w,zero))
    t.rate("changed",star!=c)
    t.rate("wrong",star!=y,star!=c)
    for name,pred in reads.items():
        t.rate(name+"/change",pred==star,c!=star)
        t.rate(name+"/error",pred==star,(c!=star)&(star!=y))
        t.rate(name+"/precision",pred==star,pred!=c)
        t.rate(name+"/moveOld",pred==c+1,c<K)
        t.rate(name+"/preserve",pred==star,c==star)
    return t


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    dev="--dev" in sys.argv
    b=np.random.default_rng(1879950 if dev else 1871101).normal(size=(32768,10))
    panels=[panel((1879951 if dev else 1870400)+j) for j in range(2)]
    print("Low eighth input, retained per panel",*(len(p[0]) for p in panels))
    if not dev:
        weights=np.load(root/"ordinary.npz")
    data=[]
    for i in range(5 if dev else 80):
        w=archive(i,16384) if dev else unpack(weights[str(1860000+i)][2].astype(float))
        seed=(1879970 if dev else 1876200)+i
        g=Frame(w,b,seed)
        row=[]
        for p in panels:
            result=measure(w,g,p,np.random.default_rng(seed))
            row.append(list(result.values()))
        data.append(row)
    v=bootstrap(list(result),np.array(data))
    print("cosine advance k1 k2 k3 pooled vs same ranks, no step, reverse, shuffled, advantage vs same ranks")
    for role in ["A","B"]:
        print(role,*(ci(v[role+"/"+k]) for k in ["k1","k2","k3","lag","other","none","back","shuffle"]),
              ci(v[role+"/lag"]-v[role+"/other"]))
    print("change, conditional wrong",ci(v["changed"]),ci(v["wrong"]))
    print("changedRecall wrongRecall precision oldToNext preservation errorGainVsHold")
    for k in v:
        if k.endswith("/change"):
            name=k.split("/")[0]
            print(name,*(ci(v[name+"/"+m]) for m in ["change","error","precision","moveOld","preserve"]),
                  ci(v[name+"/error"]-v["hold/error"]))
