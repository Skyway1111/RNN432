import sys; sys.path.insert(0,"/tmp/lh"); import numpy as np, cupy as cp
z=np.load("/tmp/lh/why/lives.npz"); W=z["W"]; ages=list(z["ages"]); F=z["curve"][:,23:32].mean(1); n=len(F)
g=np.random.default_rng(41); N=12000; X=g.standard_normal((N,10)); o=X.argsort(1); M,S=o[:,-1],o[:,-2]; x=cp.asarray(X,cp.float32); cell=M*10+S; keep=np.array([p*10+q for p in range(10) for q in range(10) if p!=q])
one=cp.asarray(np.eye(100)[cell][:,keep],cp.float32); cnt=one.sum(0); sm=cp.asarray(S)
def grid(w,part=256):
    A=[];H=[]
    for s in range(0,len(w),part):
        u=cp.asarray(w[s:s+part],cp.float32); a,R,O=u[:,:16],u[:,16:272].reshape(-1,16,16),u[:,272:].reshape(-1,10,16); h=cp.zeros((len(u),N,16),cp.float32)
        for t in range(10): h=cp.maximum(cp.matmul(h,R.swapaxes(1,2))+x[None,:,t,None]*a[:,None],0)
        p=cp.matmul(h,O.swapaxes(1,2)).argmax(2); A.append(((p==sm[None]).astype(cp.float32)@one/cnt).get()); H.append(cp.stack([(p==k).mean(1) for k in range(10)],1).get())
    return np.concatenate(A),np.concatenate(H)
G={}
for t in (4096,8192,16384): G[t]=grid(W[:,ages.index(t)])
np.savez("/tmp/lh/why/holes.npz",keep=keep,**{f"a{t}":G[t][0] for t in G},**{f"h{t}":G[t][1] for t in G})
np.set_printoptions(precision=2,suppress=True,linewidth=170)
P,Q=keep//10,keep%10; rk=lambda v:np.argsort(np.argsort(v)); sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
for t in G:
    a,h=G[t]; dev=a-a.mean(0); acc=a.mean(1); print(f"\n== step {t}: accuracy {acc.mean():.3f}. never-given answers (<1% of the time) per network {(h<.01).sum(1).mean():.2f}; situations failed almost always (<10% right) of 90: {(a<.1).sum(1).mean():.1f}, poorest tenth {(a<.1).sum(1)[F<=np.quantile(F,.1)].mean():.1f}, richest {(a<.1).sum(1)[F>=np.quantile(F,.9)].mean():.1f}")
    r=dev-dev.mean(1,keepdims=True); u,s,v=np.linalg.svd(dev,full_matrices=False); print("  share of between-network variation: overall level",round(90*dev.mean(1).var()/dev.var(0).sum(),2)," first modes",(s**2/(s**2).sum())[:6])
    byq=np.stack([a[:,Q==k].mean(1) for k in range(10)],1); byp=np.stack([a[:,P==k].mean(1) for k in range(10)],1)
    print("  mean accuracy by where the 2nd was",byq.mean(0)); print("  spread across networks            ",byq.std(0)); print("  each network's worst answer: accuracy",byq.min(1).mean().round(2)," best",byq.max(1).mean().round(2)," | worst position is",np.bincount(byq.argmin(1),minlength=10)/n)
    lag=P-Q; print("  mean accuracy by (max minus 2nd position)",{int(l):round(float(a[:,lag==l].mean()),2) for l in (-6,-4,-3,-2,-1,1,2,3,4,6)}); print("  rank corr with wealth: worst answer",round(sp(byq.min(1),F),2)," mean",round(sp(acc,F),2)," failed situations",round(sp(-(a<.1).sum(1),F),2))
