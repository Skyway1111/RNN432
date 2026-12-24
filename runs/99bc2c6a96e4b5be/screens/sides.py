import sys; sys.path[:0]=[sys.argv[1],"."]; import numpy as np
from read import *; from az.learner import initial
np.set_printoptions(precision=2,suppress=True,linewidth=170)
for j in (59,98,108):
    S,acc=load("/tmp/lh/fam",j); W,y=S[:,0],late(acc); a0=initial(5724000+j)[0,:16]; a=W[:,:16]
    f=np.arange(512)%8
    frac=(a>0).mean(0); und=np.where((frac>.03)&(frac<.97))[0]
    print(f"\n# {j} undecided units (input weight ends on either side):",und.tolist())
    for i in und:
        up=a[:,i]>0; near=(abs(a[:,i])<.05).mean()
        print(f"  unit {i:2d}: starts at {a0[i]:+.3f} (rank {np.argsort(np.argsort(abs(a0)))[i]+1} of 16 in size). positive in {up.mean():.2f} of twins, ends near {a[up,i].mean():+.2f} or {a[~up,i].mean():+.2f}, |.|<.05 in {near:.2f}. later accuracy {y[up].mean():.3f} vs {y[~up].mean():.3f}")
    G=(a[:,und]>0).astype(float) if len(und) else np.zeros((512,1))
    code=G@(2**np.arange(G.shape[1])); p=np.empty(512)
    for k in range(8):
        for c in np.unique(code):
            tr=(code==c)&(f!=k); p[(code==c)&(f==k)]=y[tr].mean() if tr.sum()>2 else y[f!=k].mean()
    print("  held-out R2 from only which side each undecided unit took:",round(r2(y,p),3)," raw weights:",round(r2(y,held(W,y)),3), " input weights:",round(r2(y,held(a,y)),3))
    for c in np.unique(code):
        m=code==c
        if m.sum()>=10: print(f"    pattern {''.join('+' if v else '-' for v in G[m][0])} n={m.sum():3d} later accuracy {y[m].mean():.3f} sd within {y[m].std():.3f}")
