"""A census of each network: which jobs get done, and how its 16 neurons are employed. Unit order never matters."""
import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np, cupy as cp
rs=np.random.default_rng(31); N=3000; X=rs.standard_normal((N,10)); q=X.argsort(1); M,S=q[:,-1],q[:,-2]; so=np.sort(X,1)
x=cp.asarray(X,cp.float32); sm=cp.asarray(S); run=np.maximum.accumulate(X,1); prev=np.c_[np.full(N,-9.),run[:,:-1]]
rec=cp.asarray(X[:,9]>prev[:,9]); p9=np.sort(X[:,:9],1); low=cp.asarray(X[:,9]<p9[:,-2])
JOBS={"dethrone: max after 2nd":M>S,"max before 2nd":M<S,"max last":M==9,"2nd last":S==9,"old pair (both in first 5)":(M<5)&(S<5)}
TG=np.c_[so[:,-1],so[:,-2],so[:,-1]-X[:,9],np.maximum(X[:,9]-prev[:,9],0),X[:,9]]; TG=cp.asarray(TG-TG.mean(0),cp.float32); PM=cp.asarray(np.eye(10)[M]-.1,cp.float32); PS=cp.asarray(np.eye(10)[S]-.1,cp.float32)
def traits(W,part=256):
    out={}
    def put(k,v): out.setdefault(k,[]).append(cp.asnumpy(v))
    for s in range(0,len(W),part):
        w=cp.asarray(W[s:s+part],cp.float32); a,R,O=w[:,:16],w[:,16:272].reshape(-1,16,16),w[:,272:].reshape(-1,10,16); K=len(w); Oc=O-O.mean(1,keepdims=True)
        h=cp.zeros((K,N,16),cp.float32); on=[]
        for t in range(10): z=cp.matmul(h,R.swapaxes(1,2))+x[None,:,t,None]*a[:,None]; h=cp.maximum(z,0); on.append((z>0).mean(1))
        on=cp.stack(on,1); l=z>0; F=cp.matmul(h,O.swapaxes(1,2)); ok=F.argmax(2)==sm[None]
        put("accuracy",ok.mean(1))
        for k,m in JOBS.items(): put("job: "+k,ok[:,cp.asarray(m)].mean(1))
        C=h-h.mean(1,keepdims=True); sd=C.std(1); g=cp.linalg.norm(Oc,axis=1); e=sd*g; w_=e/e.sum(1,keepdims=True); live=on[:,9]*(1-on[:,9])*4
        put("neurons that matter (effective number)",1/(w_**2).sum(1)); put("idle neurons",(w_<.01).sum(1)*1.); put("always on (share of voice)",(w_*(on[:,9]>.99)).sum(1)); put("switching (share of voice)",(w_*live).sum(1))
        put("switching neurons, facing up",((live>.2)&(w_>.02)&(a>0)).sum(1)*1.); put("switching neurons, facing down",((live>.2)&(w_>.02)&(a<0)).sum(1)*1.)
        put("facing up (share of voice)",(w_*(a>0)).sum(1)); put("facing up (count)",(a>0).sum(1)*1.)
        d=l[:,rec].mean(1)-l[:,low].mean(1); put("turned off by a new champion",(w_*cp.maximum(-d,0)).sum(1)); put("turned on by a new champion",(w_*cp.maximum(d,0)).sum(1))
        Cn=C/(sd[:,None]+1e-9); G=cp.matmul(Cn.swapaxes(1,2),Cn)/N; m=w_[:,:,None]*w_[:,None]; I=cp.eye(16)[None]; put("two neurons, same signal",(G**2*m*(1-I)).sum((1,2))/(m*(1-I)).sum((1,2)))
        V=cp.linalg.norm(Oc,axis=1,keepdims=True)+1e-9; J=cp.matmul((Oc/V).swapaxes(1,2),Oc/V); put("two neurons, same vote",(J**2*m*(1-I)).sum((1,2))/(m*(1-I)).sum((1,2)))
        ev=cp.linalg.eigvalsh(cp.matmul((C*g[:,None]).swapaxes(1,2),C*g[:,None])/N); ev=cp.maximum(ev,0); put("independent signals (effective number)",ev.sum(1)**2/(ev**2).sum(1))
        Z=cp.concatenate([C,cp.ones((K,N,1),cp.float32)],2).astype(cp.float64); A=cp.matmul(Z.swapaxes(1,2),Z)+1e-4*N*cp.eye(17)*cp.maximum(sd.mean(1)[:,None,None]**2,1e-9)
        def rd(T): B=cp.linalg.solve(A,cp.matmul(Z.swapaxes(1,2),T[None].astype(cp.float64))); P=cp.matmul(Z,B); return 1-((T[None]-P)**2).sum(1)/(T**2).sum(0)
        r=rd(TG); 
        for k,n in enumerate(("the max","the 2nd","max minus last","new-record jump","last input")): put("memory holds: "+n,r[:,k])
        put("memory holds: where the max was",rd(PM).mean(1)); put("memory holds: where the 2nd was",rd(PS).mean(1))
        H=C[:,:N//2]; T=PS[:N//2]; A2=cp.matmul(H.swapaxes(1,2),H).astype(cp.float64)+1e-4*N*cp.eye(16)*cp.maximum(sd.mean(1)[:,None,None]**2,1e-9)
        mu=cp.matmul((cp.asarray(np.eye(10)[S],cp.float32)[:N//2].T/cp.asarray(np.eye(10)[S][:N//2].sum(0),cp.float32)[:,None])[None],H); B=cp.linalg.solve(A2/(N//2),mu.swapaxes(1,2).astype(cp.float64)); sc=cp.matmul(C[:,N//2:].astype(cp.float64),B)-(mu.astype(cp.float64)*B.swapaxes(1,2)).sum(2)[:,None]/2
        put("accuracy with a refitted readout",(sc.argmax(2)==sm[None,N//2:]).mean(1))
        ei=cp.asarray(np.sort(np.abs(np.linalg.eigvals(cp.asnumpy(R))),1)[:,::-1].copy()); put("strongest loop",ei[:,0]); put("weight length",cp.linalg.norm(w,axis=1))
    return {k:np.concatenate(v).astype(float) for k,v in out.items()}
