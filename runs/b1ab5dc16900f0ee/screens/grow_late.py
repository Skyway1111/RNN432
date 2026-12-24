import sys; sys.path.insert(0,"runs/99bc2c6a96e4b5be"); import numpy as np
from read import load,late; from az.learner import advance
j,b=int(sys.argv[1]),int(sys.argv[2]); S,acc=load("/tmp/lh/fam",j); y=late(acc); o=np.argsort(-y)
pick=np.r_[o[:28],o[-28:]][b::4]; U=[S[k].astype("f").copy() for k in pick]; g=np.random.default_rng([5741000+j,3]); out=[]
for t in range(2048,16384,128):
    x=g.standard_normal((128,10,1024),dtype="f")
    for u in U: advance(u,t,x)
    if t+128 in (4096,8192,12288,16384): out.append(np.stack(U)[:,0])
np.savez(f"/tmp/lh/late/{j}-{b}.npz",pick=pick,good=np.isin(pick,o[:28]),W=np.stack([S[pick][:,0],*out],1),y=y[pick])
