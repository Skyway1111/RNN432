"""Independent stock AdamW kernel, direct slope labels, and complete selected-row repeats."""
import sys
import numpy as np

from az import overlap, tiny
from train import train
from records import load


def stock(input_state,seed,t,stops,stream):
    x=np.ascontiguousarray(input_state.copy())
    rng=np.random.default_rng([int(seed),int(stream)])
    modes=np.zeros(len(x),dtype=np.int32)
    out=[]
    for s in stops:
        while t<s:
            k=min(s-t,384)
            data=rng.normal(size=(k,2,1024))
            overlap.advance(t,x,modes,data,np.zeros(k,np.int32))
            t+=k
        out.append(x.copy())
    return np.stack(out,1)


def direct(w):
    i=w[...,0]>0
    slope=w[...,:2]*(w[...,6:8]-w[...,8:])
    assert (w[...,0]*w[...,1]<0).all() and (slope>0).all()
    return np.log(slope[...,0]/slope[...,1])*np.where(i,1,-1)


def natural():
    u,d,b=map(load,["prefix","ordinary","birth"])
    for j in range(6):
        s=int(u["seed"][j])
        z=np.zeros((1,3,10))
        z[0,0]=tiny.initial(s)
        assert np.array_equal(z[0,0],b["prefix"][j,0,0])
        cut=stock(z,s,0,[8192],0)
        end=stock(cut[:,0],s,8192,d["stops"],1)
        print("P1 original loop replay",s,"max state discrepancy",
              abs(cut[0,0]-u["state"][j,-1]).max(),abs(end[0]-d["state"][j]).max())


def branch(key):
    age=int(key.lstrip("realsym"))
    d,q=load(key),load(key+"p")
    sym=key.startswith("sym")
    def idx(name):
        return list(q["names"]).index(name)
    ix=[idx(name) for name in (["start","X+","Y+","D-","D+"] if sym else
                               ["start","crossV","crossM","crossR","D-","D+"])]
    stream=age*10+int(sym)
    n=12 if key=="real8192" else 4
    p,info=train(q["seed"][:n],q["init"][:n],age,age+q["horizons"],q["cfg"],stream)
    print("full replay",key,n,"arms",len(q["names"]),"max W,info discrepancy",
          np.max(abs(p[:,:,:,0]-d["w"][:n])),np.max(abs(info-d["info"][:n])))
    assert np.allclose(p[:,:,:,0],d["w"][:n],rtol=1e-12,atol=1e-12)
    # Separately compile az.overlap with its original flags, decay, gradient and optimizer loop.
    k=12 if key=="real2048" else 4
    native=np.stack([stock(q["init"][j,ix],s,age,age+q["horizons"],stream)[:,: ,0]
                     for j,s in enumerate(q["seed"][:k])])
    ref=d["w"][:k,ix]
    print("stock kernel replay",key,k,len(ix),"max W, disagreements",
          abs(native-ref).max(),np.sum(np.sign(direct(native))!=np.sign(direct(ref))))
    assert np.max(abs(native-ref))<1.e-7
    if not sym:
        spin=direct(d["w"][:,ix,-1])
        print("raw readout × input flip counts vs stock",np.sum(spin[:,:1]*spin[:,1:4]<0,axis=0))


if __name__=="__main__":
    for case in sys.argv[1:]:
        if case=="natural":
            natural()
        else:
            branch(case)
