"""How far is each learner at 2,048 from a network that only adds?"""
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys; sys.path[:0]=["runs/99bc2c6a96e4b5be","/tmp/lh"]; import numpy as np
from read import load,late,held,r2; from feat import unpack
rng=np.random.default_rng(8); N=1500; X=rng.standard_normal((N,10)); D=np.c_[X,np.ones(N)]; Qx,_=np.linalg.qr(D)
Mx=X.max(1); s=np.sort(X[:,:9],1); rec=X[:,9]>s[:,-1]; low=X[:,9]<s[:,-2]
NM=["silent share (any step)","silent share (last step)","switching at new record","logit curvature","state curvature","most silent strong unit","strongest gated pos. input","strongest gated neg. input"]
def gates(W):
    out=[]
    for w in np.array_split(W,max(1,len(W)//64)):
        a,R,O=unpack(w); O=O-O.mean(1,keepdims=True); g=np.linalg.norm(O,axis=1); h=np.zeros((len(w),N,16)); off=[]; 
        for v in X.T: z=h@R.swapaxes(1,2)+v[None,:,None]*a[:,None]; h=np.maximum(z,0); off.append((z<=0).mean(1))
        st=h.std(1)*g; st/=st.sum(1,keepdims=True); off=np.stack(off,1); l=off[:,-1]
        on=z>0; sw=(1-on[:,rec].mean(1))-(1-on[:,low].mean(1))     # silent more often when a new champion arrives
        F=h@O.swapaxes(1,2); res=lambda V:((V-Qx@(Qx.T@V))**2).sum((1,2))/((V-V.mean(1,keepdims=True))**2).sum((1,2))
        b=l*(1-l)*4*st
        out.append(np.stack([(off[:,1:].mean(1)*st).sum(1),(l*st).sum(1),(sw*st).sum(1),res(F),res(h),(l*(st>.04)).max(1),(b*(a>0)).max(1),(b*(a<0)).max(1)],1))
    return np.concatenate(out)
rank=lambda v:np.argsort(np.argsort(v))*1.; sp=lambda u,v:np.corrcoef(rank(u),rank(v))[0,1]
rows={}; full={}
for j in (59,98,108):
    S,acc=load("/tmp/lh/fam",j); G=gates(S[:,0]); y=late(acc); rows[f"family {j}"]=[sp(G[:,k],y) for k in range(8)]; full[f"family {j}"]=(r2(y,held(np.c_[G,G**2],y)),r2(y,held(S[:,0],y)))
Z=[np.load(f"/tmp/lh/states/{n}.npz") for n in range(192)]; T=np.concatenate([z["T"] for z in Z]).astype(float); np.save("/tmp/lh/T.npy",T)
for a,t in((3,2048),(4,4096)):
    G=gates(np.concatenate([z["S"][:,a,0] for z in Z])); np.save(f"/tmp/lh/gates-{t}.npy",G); rows[f"1536 at {t}"]=[-sp(G[:,k],T) for k in range(8)]; full[f"1536 at {t}"]=(r2(T,held(np.c_[G,G**2],T)),np.nan)
print("rank correlation with doing well (faster / more accurate)"); print(f"{'':30s}"+"".join(f"{k:>14s}" for k in rows))
for k,n in enumerate(NM): print(f"{n:30s}"+"".join(f"{rows[c][k]:+14.2f}" for c in rows))
print(f"{'held-out R2, all eight':30s}"+"".join(f"{full[c][0]:14.2f}" for c in rows)); print(f"{'held-out R2, raw weights':30s}"+"".join(f"{full[c][1]:14.2f}" for c in rows))
