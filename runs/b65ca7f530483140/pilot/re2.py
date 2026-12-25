import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
z=np.load("a/runs/8b1a0958aae58f03/data/shake.npz"); c=z["curves"].astype(float); S=z["S"]
D=np.random.default_rng(5795000).standard_normal((8,2,1024,432)).astype("f"); D*=0.04*np.linalg.norm(S[:,0],axis=1)[:,None,None,None]/432**0.5; D[:,:,0]=0; D=D.astype(float)
st=4096+512*(np.arange(24)+1); late=(st>=12288); L=c[...,late].mean(-1)
def split(x):
    s=np.sort(x); n=len(s); C=np.cumsum(s); k=np.arange(1,n); b=(k*(n-k)/n**2)*(C[k-1]/k-(C[-1]-C[k-1])/(n-k))**2; i=b.argmax(); return (s[i]+s[i+1])/2,b[i]/x.var()
g=np.random.default_rng(0); null=np.mean([split(g.standard_normal(1024))[1] for _ in range(200)])
print("two-group share of variance for a Gaussian:",round(null,3))
for n in range(8):
    for s in range(2):
        x=L[n,s]; t,e=split(x); hi=x>t; h=np.histogram(x,bins=16)[0]
        print(f"net {n} stream {s}: cut {t:.3f} explains {e:.2f}; hi share {hi.mean():.2f} means {x[~hi].mean():.3f}/{x[hi].mean():.3f} gap {x[hi].mean()-x[~hi].mean():.3f}; hist {h}")
print("\nmean curves of low and high groups, by step"); print("steps",st)
for n in (0,5,1,2):
    for s in range(2):
        t,e=split(L[n,s]); hi=L[n,s]>t; a,b=c[n,s][~hi],c[n,s][hi]; d=(b.mean(0)-a.mean(0)); sd=np.sqrt((a.var(0)+b.var(0))/2)
        print(f"net {n} s{s} gap ",d); print(f"          d'  ",np.round(d/sd,1))
# linear direction as a classifier of the group on the other stream
def ridge(X,y,lam): return np.linalg.solve(X.T@X+lam*len(X)*X.var()*np.eye(432),X.T@(y-y.mean()))
def auc(p,h): r=np.argsort(np.argsort(p)); a=h.sum(); return (r[h].sum()-a*(a-1)/2)/(a*(~h).sum())
print("\nfit group on stream s, AUC on other stream; and within-group R of residual graded part")
for n in (0,5):
    for s in range(2):
        t,_=split(L[n,s]); y=(L[n,s]>t)*1.; b=ridge(D[n,s],y,.3); t2,_=split(L[n,1-s]); h=L[n,1-s]>t2; p=D[n,1-s]@b
        res=[np.corrcoef(p[m],L[n,1-s][m])[0,1] for m in (h,~h)]; print(n,s,"AUC",round(auc(p,h),3),"within-group r",np.round(res,2))
