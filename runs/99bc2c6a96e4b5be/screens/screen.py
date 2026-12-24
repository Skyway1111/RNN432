import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np; from feat import *
from pathlib import Path
N=[n for n in range(int(sys.argv[1])) if Path(f"/tmp/lh/states/{n}.npz").exists()]; Z=[np.load(f"/tmp/lh/states/{n}.npz") for n in N]
S=np.concatenate([z["S"][:,:,0] for z in Z]); T=np.concatenate([z["T"] for z in Z]).astype(float); grp=np.repeat(N,8)
print(len(T),"starts, sd",T.std().round(),"misses",(T==24064).mean().round(3))
w=S[:4,0].copy(); c=np.exp(np.random.default_rng(0).normal(size=16)); v=w.astype(float); v[:,:16]*=c; v[:,16:272]=(w[:,16:272].reshape(-1,16,16)*c[:,None]/c).reshape(-1,256); v[:,272:]=(w[:,272:].reshape(-1,10,16)/c).reshape(-1,160)
A,B=families(w),families(v); print("not rescaling invariant:",[k for k in A if not np.allclose(A[k],B[k],atol=1e-6)])
ages=(0,512,1024,2048,4096); F=[families(S[:,a]) for a in range(5)]
print(f"{'held-out R2 at step':26s}"+"".join(f"{t:8d}" for t in ages)); 
for k in F[0]: print(f"{k:26s}"+"".join(f"{r2(T,ridge(F[a][k],T,grp,std=F[a][k].shape[1]<100)):8.3f}" for a in range(5)),flush=True)
