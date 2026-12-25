from lab import *
np.set_printoptions(precision=2,suppress=True,linewidth=210)
z=np.load(H+"fresh5.npz"); a=z["a"]; y=a[:,15:24].mean(1); cut,_=split(y); hi=y>cut; W=z["W"]; S,_,_,_=load()
x=np.random.default_rng(8).standard_normal((4000,10)).astype("f"); run_=np.maximum.accumulate(x,1); prev=run_[:,8]; s2=np.sort(x[:,:9],1)[:,-2]; T={"last":x[:,9],"max prev":prev,"2nd prev":s2,"(x-max)+":np.maximum(x[:,9]-prev,0),"(max-x)+":np.maximum(prev-x[:,9],0),"new max":(x[:,9]>prev)*1.}
def rep(w,t):
    Z,f=states(w,x); h9,h8=np.maximum(Z[9],0),np.maximum(Z[8],0); O=w[:,272:].reshape(-1,10,16); O=O-O.mean(1,keepdims=True); v=h9.std(1)*np.linalg.norm(O,axis=1); v/=v.sum(1,keepdims=True)
    u=h9[:,:,1]; print(f"  {t}: unit1 on {(Z[9][:,:,1]>0).mean():.2f}, share of readout {v[:,1].mean():.2f}, self weight {w[:,16+17].mean():.2f}; corr with "+", ".join(f"{k} {np.mean([np.corrcoef(q,m)[0,1] if q.std()>0 else 0 for q in u]):+.2f}" for k,m in T.items()))
rep(S[5:6,0],"4096 parent")
for i,t in ((3,6144),(5,7168),(7,8192),(11,10240),(23,16384)):
    for n,m in (("hi",hi),("lo",~hi)): rep(W[m,i][:20],f"{t} {n}")
M,Q=np.argsort(x,1)[:,-1],np.argsort(x,1)[:,-2]
for i,t in ((7,8192),(11,10240),(23,16384)):
    r=[]
    for m in (hi,~hi):
        ok=(states(W[m,i][:20],x)[1].argmax(2)==Q[None]).mean(0); r.append([ok[M==9].mean(),ok[Q==9].mean(),ok[M>Q].mean(),ok[M<Q].mean()]+[ok[Q==q].mean() for q in range(10)])
    print(t,"hi-lo accuracy: max last, 2nd last, max after 2nd, max before 2nd | by position of 2nd 0..9",np.round(np.array(r[0])-np.array(r[1]),2))
