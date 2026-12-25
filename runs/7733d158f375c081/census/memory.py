"""How much of each past input can still be read from the final state, at several noise floors."""
import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np, cupy as cp
z=np.load("/tmp/lh/why/lives.npz"); W=z["W"]; ages=list(z["ages"]); F=z["curve"][:,23:32].mean(1); n=len(F); g=np.random.default_rng(43); N=2500; X=cp.asarray(g.standard_normal((N,10)),cp.float32)
D=X-X.mean(0); FL=(1e-5,1e-3,1e-2,1e-1)
def mem(w,part=256):
    out=[]
    for s in range(0,len(w),part):
        u=cp.asarray(w[s:s+part],cp.float32); a,R=u[:,:16],u[:,16:272].reshape(-1,16,16); h=cp.zeros((len(u),N,16),cp.float32)
        for t in range(10): h=cp.maximum(cp.matmul(h,R.swapaxes(1,2))+X[None,:,t,None]*a[:,None],0)
        C=(h-h.mean(1,keepdims=True)).astype(cp.float64); K=cp.matmul(C.swapaxes(1,2),C)/N; tr=cp.trace(K,axis1=1,axis2=2)[:,None,None]/16; B=cp.matmul(C.swapaxes(1,2),D[None].astype(cp.float64))/N; r=[]
        for f in FL: r.append((B*cp.linalg.solve(K+f*tr*cp.eye(16)+1e-12*cp.eye(16),B)).sum(1)/(D**2).mean(0))
        out.append(cp.stack(r,1).get())
    return np.concatenate(out)                      # network, floor, position
rk=lambda v:np.argsort(np.argsort(v)); sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]; np.set_printoptions(precision=2,suppress=True,linewidth=170); R={}
for t in ages[1:7]:
    m=mem(W[:,ages.index(t)]); R[str(t)]=m; print(f"\nstep {t}: slots remembered (of 10) at noise floors {FL}: {m.sum(2).mean(0)}  spread {m.sum(2).std(0)}")
    print("   rank corr of total memory with wealth",np.array([sp(m[:,f].sum(1),F) for f in range(4)]),"| by position 0..9 at floor .01",np.array([sp(m[:,2,k],F) for k in range(10)]))
    print("   how much of each position is readable, floor .01",m[:,2].mean(0),"| oldest three: corr",np.array([sp(m[:,f,:3].sum(1),F) for f in range(4)]).round(2))
np.savez("/tmp/lh/why/memory.npz",**R)
