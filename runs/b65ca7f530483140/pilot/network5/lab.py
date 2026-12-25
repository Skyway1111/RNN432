import sys,os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); ROOT=os.environ.get("ROOT","."); sys.path.insert(0,ROOT)
import numpy as np
from multiprocessing import Pool
from az.learner import advance
def states(W,x):
    """(n,432) weights, (rows,10) inputs -> list of ten pre-activation arrays (n,rows,16) and logits."""
    W=np.asarray(W,"f"); x=np.asarray(x,"f"); a,R,O=W[:,:16],W[:,16:272].reshape(-1,16,16),W[:,272:].reshape(-1,10,16); h=np.zeros((len(W),len(x),16),"f"); Z=[]
    for t in range(10): z=h@R.swapaxes(1,2)+x[None,:,t,None]*a[:,None]; h=np.maximum(z,0); Z.append(z)
    return Z,h@O.swapaxes(1,2)
def choices(W,x): return np.concatenate([states(W[i:i+1],x)[1].argmax(2) for i in range(len(W))]),np.argsort(x,1)[:,-2]
H=os.environ.get("WORK",".")+"/"  # fresh runs are written and read here
def _job(a):
    states,t0,end,seed,every,rows=a; U=[np.ascontiguousarray(s,dtype="f").copy() for s in states]; g,e=np.random.default_rng([770,seed]),np.random.default_rng([771,seed]); acc=[];kept=[]
    for t in range(t0,end,every):
        x=g.standard_normal((every,10,1024),dtype="f")
        for u in U: advance(u,t,x)
        p,y=choices(np.stack([u[0] for u in U]).astype(float),e.standard_normal((rows,10))); acc.append((p==y).mean(1)); kept.append(np.stack([u.copy() for u in U]))
    return np.array(acc).T,np.stack(kept,1)
def run(states,t0,end,seed,every=512,rows=16384,procs=4,keep=True):
    """All learners see the same stream `seed`. Returns accuracy (n, checks) and states (n, checks, 3, 432)."""
    k=np.array_split(np.arange(len(states)),procs)
    with Pool(procs) as p: r=p.map(_job,[(states[i],t0,end,seed,every,rows) for i in k if len(i)])
    return np.concatenate([a for a,_ in r]),(np.concatenate([b for _,b in r]) if keep else None)
def load():
    z=np.load(ROOT+"/runs/8b1a0958aae58f03/data/shake.npz"); S=z["S"]; c=z["curves"].astype(float); D=np.random.default_rng(5795000).standard_normal((8,2,1024,432)).astype("f"); D*=0.04*np.linalg.norm(S[:,0],axis=1)[:,None,None,None]/432**0.5; D[:,:,0]=0
    return S,D.astype(float),c[...,15:24].mean(-1),c
def split(x):
    s=np.sort(x); n=len(s); C=np.cumsum(s); k=np.arange(1,n); b=(k*(n-k)/n**2)*(C[k-1]/k-(C[-1]-C[k-1])/(n-k))**2; i=b.argmax(); return (s[i]+s[i+1])/2,b[i]/x.var()
def direction(D,L,n,lam=.3):
    X=D[n].reshape(-1,432); y=np.concatenate([(L[n,s]>split(L[n,s])[0])*1.-(L[n,s]>split(L[n,s])[0]).mean() for s in (0,1)]); return np.linalg.solve(X.T@X+lam*len(X)*X.var()*np.eye(432),X.T@y)
