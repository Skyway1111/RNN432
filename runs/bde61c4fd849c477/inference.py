"""Paired inference. Each row has one initialization and its own data streams."""
import numpy as np
from experiments.lessons.measure import hit
from probe import E,H,I,NAMES

class Bands:
    def __init__(self,n):
        g=np.random.default_rng(5657000)
        self.w=g.multinomial(n,np.full(n,1/n),size=20000).astype(float)/n
    def mean(self,x):
        x=np.asarray(x)
        return np.concatenate([x.mean(axis=0,keepdims=True),self.w@x])
    def corr(self,x,y):
        a=x-x.mean()
        b=y-y.mean()
        q=self.mean(np.column_stack([a,b,a*a,b*b,a*b]))
        e,f,a2,b2,ab=q.T
        return (ab-e*f)/np.sqrt((a2-e*e)*(b2-f*f))
    def table(self,items,threshold=None):
        keys=list(items)
        full=np.array(list(items.values())).T
        p=full[0]
        x=full[1:]
        if not np.isfinite(x).all():
            raise ValueError("undefined draws")
        s=x.std(0,ddof=1)
        std=np.maximum(s,1e-13)
        z=np.quantile((np.abs(x-p)/std).max(1),.95)
        lo=p-z*s
        hi=p+z*s
        l,h=np.quantile(x,[.025,.975],axis=0)
        assert threshold is None or len(threshold)==len(keys)
        print(f"point [95% marginal quantiles] [95% joint, multiplier {z:.4f}]")
        for j,k in enumerate(keys):
            tail=""
            if threshold is not None:
                q=threshold[j]
                if isinstance(q,tuple):
                    yes=lo[j]>q[0] and hi[j]<q[1]
                    no=hi[j]<q[0] or lo[j]>q[1]
                else:
                    yes=lo[j]>q
                    no=hi[j]<q
                tail=f" vs {q} "+("supported" if yes else "refuted" if no else "unresolved")
            print(f"{k:29s} {p[j]:10.5f} [{l[j]:10.5f},{h[j]:10.5f}] "
                  f"[{lo[j]:10.5f},{hi[j]:10.5f}]{tail}")
    def point(self,x):
        a=self.mean(x)
        lo,hi=np.quantile(a[1:],[.025,.975])
        return f"{a[0]:.5f} [{lo:.5f},{hi:.5f}]"

def scores(z):
    pooled=z["checks"].mean(-1)/16384
    t=hit(pooled.swapaxes(1,2))
    ac=z["extra"].mean(-1)/16384
    return pooled,t,ac

def first(z,boot):
    p,t,c=scores(z)
    A=c[:,-1]
    m=boot.mean
    delta=lambda v:v[:,E]-v[:,H]
    def gap(s):
        return (s[:,E,1]-s[:,E,0])-(s[:,I,1]-s[:,I,0])
    print("\nP1 native outcomes. A is at 10240. G=confidence minus A on independent test.")
    boot.table({"E-H A":m(delta(A[:,0])),"E-I A":m(A[:,0,E]-A[:,0,I]),
                "I-H A":m(A[:,0,I]-A[:,0,H]),"H-E restricted T":m(t[:,H]-t[:,E]),
                "I-E restricted T":m(t[:,I]-t[:,E]),"E-I G release":m(gap(z["sc"][:,0])),
                "E-I G +512":m(gap(z["after"]))},[.03,.01,0,1536,1024,.08,(-.02,.02)])
    print("\nP2 E-H prerelease paired prediction of +2048 gap. Loss signs reversed.")
    sc=z["sc"]
    y=delta(A[:,0])
    x=delta(sc[:,4,:,0])
    q=delta(z["quart"][:,1,:,0])
    r=boot.corr(x,y)
    rivals={"native A":sc[:,0,:,0],"native -CE":-sc[:,0,:,2],
            "native -TCE":-sc[:,0,:,3],"mixed direction":z["quart"][:,1,:,0]}
    terms={"refit A":m(x),"refit mixed direction":m(q),"r(refit A,y)":r}
    terms.update({"r advantage vs "+k:r-boot.corr(delta(v),y) for k,v in rivals.items()})
    boot.table(terms,[0]*len(terms))
    print("\nP3 A after discarding readout and moments, matching activation and response RMS")
    x=delta(A[:,7])
    boot.table({"refit E-H":m(x),"refit minus half native":m(x-.5*y),
                "refit E-I":m(A[:,7,E]-A[:,7,I]),"refitY E-H":m(delta(A[:,8]))},[0]*4)
    print("\nP4 A after one change relative to half native E-H gap")
    boot.table({NAMES[k]+" minus half native":m(delta(A[:,k])-.5*y) for k in range(1,6)},[0]*5)
