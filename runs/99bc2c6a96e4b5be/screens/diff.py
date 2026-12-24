import sys; sys.path.insert(0,sys.argv[1]); import numpy as np; from read import late
g=np.random.default_rng(1); K=g.integers(0,48,(10000,48))
for j in (59,98,108):
    L=np.stack([late(np.load(f"/tmp/lh/steer/steer-{j}-{k}.npz")["acc"]) for k in range(48)]); d=(L[:,1]-L[:,2]-L[:,3]+L[:,4])/2
    print(j,"light minus random, signed %.4f"%d.mean(),np.percentile(d[K].mean(1),[2.5,97.5]).round(4),"| typical size of one random nudge %.4f"%abs((L[:,3]-L[:,4])/2).mean(),"one light nudge %.4f"%abs((L[:,1]-L[:,2])/2).mean())
