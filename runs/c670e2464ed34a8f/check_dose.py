"""Independent physical-radius and AdamW replay for the step-length interventions."""
import argparse
import numpy as np
import torch
from scipy.linalg import eigh

from bridge import field,gram,law_data
from bridge_run import TMP
from check_bridge import physical
from dose import D,N,H,T,EVAL,R,sample_rows


def audit(s,z,delta,size,names):
    rng=np.random.default_rng([s,D,N,T,11])
    w=torch.nn.Parameter(torch.tensor(np.tile(z[0],(4,1))))
    opt=torch.optim.AdamW([w],weight_decay=.001)
    opt.state[w]={"step":torch.tensor(float(T)),"exp_avg":torch.tensor(np.tile(z[1],(4,1))),
                  "exp_avg_sq":torch.tensor(np.tile(z[2],(4,1)))}
    distance=[]
    for k in range(H):
        t=T+k
        lr=.04/np.sqrt(D)*min(1,t/16384)*max(.01,.01**(2*t/2**20))
        opt.param_groups[0]["lr"]=lr
        x=rng.standard_normal((1024,N))
        y=x.argsort(axis=1)[:,-2]
        previous=w.detach().clone()*(1-lr*.001)
        w.grad=torch.tensor(np.stack([physical(q,x,y,D,N,a)
                            for q,a in zip(w.detach().numpy(),(1/16,.5,.5,1/16))]))
        opt.step()
        with torch.no_grad():
            raw=w-previous
            length=raw.norm(dim=1)
            actual=length[:2]/length[2:]
            w[2:]=previous[2:]+raw[2:]*actual[:,None]
            distance.append((w-previous).norm(dim=1).numpy()*(1-.9**(t+1))/lr)
    endpoint=w.detach().numpy()
    discrepancy=abs(endpoint-endpoint[1]-delta[:4]).max()
    size_err=abs(np.array(distance).T-size[:4]).max()
    print("seed",s,"stock-through-64 max W response, normalized data-step length",discrepancy,size_err)
    assert max(discrepancy,size_err)<1e-7

    # Independently diagonalize the generalized curvature problem H v = λ D^-1 v.
    rng=np.random.default_rng([s,D,N,T,2])
    x=rng.standard_normal((2048,N))
    x*=np.sqrt(N/(x*x).sum(1,keepdims=True))
    K,_=gram(field.unpack(z[0],D,N),x,law_data(N)[0])
    metric=np.sqrt(z[2]/(1-.999**T))+1e-8
    eig,basis=eigh(K,np.diag(metric))
    lr0=.04/np.sqrt(D)*(T/16384)*.01**(2*T/2**20)
    fast=lr0*eig>(1-np.sqrt(.9))**2/.1
    U=basis[:,fast]
    errors=[]
    for name,j in (("fast",0),("nFast",2),("fFast",names.index("forecast"))):
        expected=U@(U.T@(metric*delta[j]))
        errors.append(np.max(abs(expected-delta[names.index(name)])))
    print("seed",s,"generalized rank",fast.sum(),"fast component max errors",errors)
    assert max(errors)<1e-9


def independent_scores(folder,data,boot):
    names=list(data["names"])
    root=np.random.default_rng(2305003)
    c=data["counts"]
    print("independent bootstrap PCG64 2305003, draws",boot)
    def f(cnt,k):
        a=cnt[...,names.index(k),:]
        return 2*a[...,2]/(a[...,0]+a[...,1])
    for k,l in [("hybrid","forecast"),("evenSlow","evenFast"),("norm","shuffle"),("fast","slow")]:
        exact=f(c.sum(0),k)-f(c.sum(0),l)
        samples=[]
        for _ in range(boot//500):
            rows=root.integers(0,len(c),(500,len(c)))
            counts=c[rows].sum(1)
            samples.append(f(counts,k)-f(counts,l))
        print(k,l,exact,np.quantile(np.concatenate(samples),[.025,.975]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    p.add_argument("--limit",type=int,default=2)
    args=p.parse_args()
    folder=TMP/args.folder
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    z,seeds,*_=sample_rows(folder)
    data=np.load(folder/"doses.npz")
    assert np.array_equal(seeds,data["seeds"])
    for i,s in enumerate(seeds[:args.limit]):
        audit(s,z[i],data["delta"][i],data["size"][i],list(data["names"]))
    independent_scores(folder,data,20000 if len(seeds)>2 else 500)
