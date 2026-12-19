"""Fresh suffixes for the small-network zero-mean force under last-input reassignment."""
import sys
import numpy as np
import torch

from base import ROOT, digest, read
from terminal import gradient, measure, signal, validate
from report import CI


FILE = ROOT/"coupling.npz"


def examine(i):
    initial = read("terminal",i)["3/state"]
    keys = [2119850,2119851,2119852] if i<0 else [2116800+i,2116900+i,2115800+i]
    first,other = [torch.Generator().manual_seed(k) for k in keys[:2]]
    live = np.tile(initial,(2,2,2,2,1,1))
    p0 = 1/(np.sqrt(initial[2]/(1-.999**1024))+1.e-8)
    for t in range(1024,1152):
        x = torch.randn((1024,3),generator=first).double().numpy()
        z = x.copy()
        z[:,2] = torch.randn(1024,generator=other).numpy()
        batches = x,z
        T = list(map(signal,batches))
        rate = .02*t/16384*.01**(t/2**19)
        for j,u in enumerate(batches):
            y = np.eye(3)[u.argsort(1,kind="stable")[:,1]]
            for k,target in enumerate(T):
                for h,dose in enumerate((1,-1)):
                    for a in range(2):
                        w,m,v = live[a,j,k,h]
                        g = gradient(w,u,y,target,4,"B",dose)
                        if t==1024 and a==0 and i in (-13,0):
                            validate(u,target,g,w,y,4,"B",dose)
                        m *= .9
                        m += .1*g
                        v *= .999
                        v += .001*g*g
                        p = p0 if a else 1/(np.sqrt(v/(1-.999**(t+1)))+1.e-8)
                        w *= 1-.001*rate
                        w -= rate*p*m/(1-.9**(t+1))
    assert np.isfinite(live).all()
    x = np.random.default_rng(keys[2]).standard_normal((16384,3))
    y = x.argsort(1,kind="stable")[:,1]
    T = signal(x)
    result = np.empty((2,2,2,4))
    for a,j,k in np.ndindex(result.shape[:3]):
        (p,b),(m,c) = [measure(x,v[0],T,4,y) for v in live[a,j,k]]
        result[a,j,k] = np.r_[.5*(b-c),np.mean(p.argmax(1)!=m.argmax(1))]
    print("coupling",i,*keys,digest({"final":live,"statistics":result}))
    return result


def report(data,dev):
    c = CI(len(data),dev)
    L,M = c.line,c.avg
    delta = []
    for a,key in enumerate(("Adam","fixed")):
        x = data[:,a]
        same = (x[:,0,0]+x[:,1,1])/2
        swap = (x[:,0,1]+x[:,1,0])/2
        for j,metric in enumerate(("Z","accuracy","choice","changes")):
            for label,u in (("same",same),("swap",swap),("same-swap",same-swap)):
                L(key+" "+metric+" "+label,M(u[:,j]))
        delta.append((same-swap)[:,0])
    L("Adam minus fixed Z coupling",M(delta[0]-delta[1]))


if __name__=="__main__":
    mode = sys.argv[1]
    assert mode in ("dev","collect","audit","recount")
    ids = [-13] if mode=="dev" else [0] if mode=="audit" else range(48)
    values = np.stack([examine(i) for i in ids])
    print("coupling archive",len(ids),digest({"values":values}))
    if mode!="dev":
        if mode=="collect" and not FILE.exists():
            np.savez_compressed(FILE,values=values)
        with np.load(FILE) as f:
            np.testing.assert_array_equal(f["values"][:len(ids)],values)
    if mode!="audit":
        report(values,mode=="dev")
