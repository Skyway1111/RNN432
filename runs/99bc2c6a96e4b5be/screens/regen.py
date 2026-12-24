"""Rebuild early states of the 1,536 already timed starts on their own streams."""
import sys; sys.path.insert(0,"runs/668da8273421f287")
import numpy as np
from az.learner import advance,initial
from transplant import PARTS,swap
AGES=(0,512,1024,2048,4096)
D="runs/668da8273421f287/data/"
for n in map(int,sys.argv[1:]):
    z=np.load(D+f"seed-{n}.npz"); base=initial(int(z["seed"]))
    S=[swap(initial(5732000+10*n+k),base,p) for k,p in enumerate(PARTS)]+[swap(base,initial(5732000+10*n+3+k),p) for k,p in enumerate(PARTS)]
    g=np.random.default_rng(5734000+n); p=np.arange(16)
    while (p==np.arange(16)).any(): p=g.permutation(16)
    m=base.copy(); m[0,16:272]=base[0,16:272].reshape(16,16)[np.ix_(p,p)].ravel()
    S+= [m,base.copy()]
    T=np.r_[z["share"],z["replace"],np.load(D+f"align-{n}.npz")["clock"][1],np.load(D+f"intact-{n}.npz")["clock"]]
    g=np.random.default_rng([5730000+n]); out=[np.stack(S)]
    for t in range(0,4096,128):
        x=g.standard_normal((128,10,1024),dtype="f")
        for u in S: advance(u,t,x)
        if t+128 in AGES: out.append(np.stack(S))
    np.savez(f"/tmp/lh/states/{n}.npz",S=np.stack(out,1),T=T)
