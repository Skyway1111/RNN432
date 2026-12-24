import sys; sys.path[:0]=["runs/99bc2c6a96e4b5be","/tmp/lh"]; import numpy as np
from read import load,late; from inside import states; from feat import unpack
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=2,suppress=True,linewidth=190)
x=np.random.default_rng(5).standard_normal((4096,10)); s=np.sort(x,1); q=x.argsort(1)
run=np.maximum.accumulate(x,1); prev=np.c_[np.full(len(x),-9.),run[:,:-1]]
T={"last x":x[:,-1],"max":s[:,-1],"2nd":s[:,-2],"min":s[:,0],"record":np.maximum(x[:,-1]-prev[:,-1],0),"max-last":s[:,-1]-x[:,-1],"mean":x.mean(1),"when max":q[:,-1]*1.,"x8":x[:,-2]}
for j in map(int,sys.argv[1:]):
    S,acc=load("/tmp/lh/fam",j); W,y=S[:,0],late(acc); X=W-W.mean(0); u,d,v=np.linalg.svd(X,full_matrices=False); z=(u*d)[:,:4]
    best=min((kmeans2(z,5,seed=r,minit="++") for r in range(20)),key=lambda c:((z-c[0][c[1]])**2).sum()); lab=best[1]
    order=sorted(np.unique(lab),key=lambda c:-y[lab==c].mean())
    print(f"\n### family {j}: between-clump share of outcome variance {1-sum(((y[lab==c]-y[lab==c].mean())**2).sum() for c in order)/((y-y.mean())**2).sum():.2f}")
    for c in order:
        m=np.where(lab==c)[0]; w=W[m]; a,R,O=unpack(w); H=states(w[:24],x)[:,-1]; on=(H>0).mean((0,1)); g=np.linalg.norm(O-O.mean(1,keepdims=True),axis=1)
        print(f"\nclump n={len(m)} later accuracy {y[m].mean():.3f} (sd {y[m].std():.3f}); at 2,560 {acc[m,0].mean():.3f}")
        sd=H.std(1).mean(0); eff=(sd*g[:24].mean(0)); o=np.argsort(-eff)[:9]
        print("  unit      "+" ".join(f"{i:6d}" for i in o)); print("  input     "+" ".join(f"{a[:,i].mean():+6.2f}" for i in o)); print("  self loop "+" ".join(f"{R[:,i,i].mean():+6.2f}" for i in o)); print("  strength  "+" ".join(f"{eff[i]:6.2f}" for i in o)); print("  fires     "+" ".join(f"{on[i]:6.2f}" for i in o))
        for n,t in T.items():
            c0=[np.mean([np.corrcoef(H[k,:,i],t)[0,1] if H[k,:,i].std()>1e-9 else 0 for k in range(6)]) for i in o]; print(f"  {n:9s} "+" ".join(f"{v:+6.2f}" for v in c0))
