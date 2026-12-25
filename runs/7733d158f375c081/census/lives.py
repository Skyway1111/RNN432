import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np
from fast import race,pack
g=np.random.default_rng(5760000); W=g.uniform(-.25,.25,(4096,432)).astype("f"); ages=(512,1024,2048,4096,8192,16384,24576)
t,c,S=race(pack(W),21,end=24576,keep=ages); np.savez("/tmp/lh/why/lives.npz",W=np.stack([W,*(S[a][:,0] for a in ages)],1),ages=(0,*ages),curve=c.astype("f"),clock=t)
