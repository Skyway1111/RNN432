import sys; sys.path[:0]=["/tmp/lh"]; import numpy as np; from feat import run
np.set_printoptions(precision=2,suppress=True,linewidth=190)
x=np.random.default_rng(6).standard_normal((40000,10)); q=x.argsort(1); M,S,T=q[:,-1],q[:,-2],q[:,-3]; s=np.sort(x,1)
C={"max arrives last":M==9,"2nd arrives last":S==9,"last is neither":(M<9)&(S<9),"max after 2nd":M>S,"max before 2nd":M<S,"max after 2nd, not last":(M>S)&(M<9),"both in first five":(M<5)&(S<5),"both in last three":(M>6)&(S>6),"close 2nd-3rd (<.1)":s[:,-2]-s[:,-3]<.1,"clear 2nd-3rd (>.5)":s[:,-2]-s[:,-3]>.5}
R={}
for j in (59,98,108):
    Z=[np.load(f"/tmp/lh/late/{j}-{b}.npz") for b in range(4)]; W=np.concatenate([z["W"] for z in Z]); g=np.concatenate([z["good"] for z in Z])
    P=run(W[:,4],x).argmax(-1); ok=P==S; se=lambda v:np.sqrt(v[g].var()/g.sum()+v[~g].var()/(~g).sum())
    print(f"\n### family {j} at 16,384, new data: best twins {ok[g].mean():.3f}, worst {ok[~g].mean():.3f}")
    gap=ok[g].mean()-ok[~g].mean()
    for n,m in C.items():
        v=ok[:,m].mean(1); print(f"  {n:26s} {m.mean():.2f} of inputs  best {v[g].mean():.3f} worst {v[~g].mean():.3f}  gap {v[g].mean()-v[~g].mean():+.3f} +- {2*se(v):.3f}  part of total gap {(v[g].mean()-v[~g].mean())*m.mean()/gap:.2f}")
    for n,t in(("2nd at position",S),("max at position",M)):
        v=np.stack([ok[:,t==k].mean(1) for k in range(10)],1); print(f"  gap by {n} 0..9",v[g].mean(0)-v[~g].mean(0))
    w=~ok; print("  wrong answers picked, best then worst: the max",[round(((P==M)&w)[k].mean(),3) for k in (g,~g)],"the 3rd",[round(((P==T)&w)[k].mean(),3) for k in (g,~g)],"other",[round((w&(P!=M)&(P!=T))[k].mean(),3) for k in (g,~g)])
