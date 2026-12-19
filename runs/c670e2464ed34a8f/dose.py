"""Which part of the radius response does the changing Adam step length carry?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from az import response,field
from bridge import BRANCH,MODELS,TWIN_STOPS,batch,unit,forward,backward,softmax,step,gram,law_data
from bridge_run import gather,seal,winner,EVAL,TMP
from score import Stat,agree

D,N,T,H=16,10,4096,64
NAMES=("A","B","norm","direction","mean","shuffle","local","ratio","late","early")
AUX=("prior","forecast","hybrid","fast","slow","nFast","nSlow","fFast","fSlow",
     "nFast+fSlow","pFast+fSlow","swapFast","swapSlow","evenFast","evenSlow",
     "forecast+nFast","forecast+nSlow","randomFast","randomSlow")
R=slice(D,D*(D+1))


def gradient(theta,x,y,law):
    w=field.unpack(theta[0],D,N)
    h,z=forward(w,x)
    pairs,mu=law_data(N)
    q=sum(r*p*softmax(r*z) for r,p in zip(*pairs[law]))
    q[np.arange(len(y)),y]-=mu
    return backward(w,x,h,q)


def copy_steps(z,s,stream):
    rng=np.random.default_rng([s,D,N,T,stream])
    steps=response.rates(D,T,H)/(1-.9**(T+np.arange(H)+1))
    theta=np.repeat(z[None],len(NAMES),axis=0)
    size=np.zeros((len(NAMES),H))
    data=[]
    for j in range(H):
        x,y=batch(rng,N)
        data.append((unit(x),y))
        for a in range(2):
            size[a,j]=step(theta[a],gradient(theta[a],*data[-1],a),T+j,D)
    a,b=size[:2]
    p=np.random.default_rng([s,D,N,T,13]).permutation(a/b)
    mean=b*((steps@a)/(steps@b))
    shuffled=b*p*((steps@a)/(steps@(b*p)))
    for j,(x,y) in enumerate(data):
        match=(a[j],b[j],mean[j],shuffled[j],None,None,
               a[j] if j>=48 else None,a[j] if j<48 else None)
        for i,target in enumerate(match,2):
            q=theta[i]
            g=gradient(q,x,y,int(i!=3))
            if i==6:
                target=step(q.copy(),gradient(q,x,y,0),T+j,D)
            if i==7:
                target=step(q.copy(),g,T+j,D)*a[j]/b[j]
            size[i,j]=step(q,g,T+j,D,match=target)
    return theta[:,0].copy(),size,steps


def basis(z,s):
    rng=np.random.default_rng([s,D,N,T,2])
    x=rng.standard_normal((2048,N))
    x*=np.sqrt(N/(x*x).sum(1,keepdims=True))
    H0,_=gram(field.unpack(z[0],D,N),x,law_data(N)[0])
    scale=response.scale(z[2],T)
    eig,U=response.modes(H0,scale)
    v=response.rates(D,T,1)[0]*eig
    # The homogeneous β=.9 two-lag recursion has complex roots beyond this cut.
    keep=v>(1-np.sqrt(.9))**2/.1
    return scale,U[:,keep],v


def row(z,s,previous,forecast,stream=11):
    weights,size,lr=copy_steps(z,s,stream)
    B=weights[1]
    x=weights-B
    A=x[0]
    norm=x[2]
    scale,V,curvature=basis(z,s)
    def fast(u):
        return scale*(V@(V.T@(u/scale)))
    a,n,p,f=map(fast,[A,norm,previous,forecast])
    alt=[previous,forecast,forecast+norm,a,A-a,n,norm-n,f,forecast-f,
         n+forecast-f,p+forecast-f,A-a+p,a+previous-p]
    ef,es=p-a,previous-p-A+a
    u,v=np.linalg.norm(ef),np.linalg.norm(es)
    length=min(u,v)
    # Same Euclidean dose removed from either residual, never amplifying a mode.
    alt.extend([A+ef*length/u,A+es*length/v,forecast+n,forecast+norm-n])
    random=np.random.default_rng([s,D,N,T,14]).standard_normal(V.shape)
    Q=np.linalg.qr(random)[0]
    rng_fast=scale*(Q@(Q.T@(A/scale)))
    alt.extend([rng_fast,A-rng_fast])
    delta=np.vstack([x,*alt])
    rng=np.random.default_rng([s,D,N,T,12])
    evalx=rng.standard_normal((EVAL,N))
    labels=evalx.argsort(axis=1)[:,-2]
    answers=np.array([winner(B+w,evalx,D,N) for w in delta])
    assert np.array_equal(answers[0],winner(weights[0],evalx,D,N))
    y,b=answers[0],answers[1]
    target=y!=b
    hit=target&(answers==y)
    counts=np.stack([np.full(len(answers),target.sum()),(answers!=b).sum(1),hit.sum(1),
                     (answers==labels).sum(1),np.full(len(answers),(target&(y!=labels)).sum()),
                     (hit&(y!=labels)).sum(1)],1)
    W=delta[:,R]
    sq=lambda w:(w*w).sum(-1)
    scores=np.stack([sq(W),sq(W-W[0]),agree(W,W[0]).mean(1),sq(delta),sq(delta-A)],1)
    lengths=size@lr
    checks=np.r_[np.max(abs(size[0]-size[2])),np.max(abs(size[1]-size[3])),
                 np.max(abs(lengths[[4,5]]-lengths[0]))]
    metrics=np.r_[V.shape[1],curvature[0],np.std(size[0]/size[1]),lengths[0]/lengths[1],
                  np.linalg.norm((A-a)/scale),np.linalg.norm(a/scale),checks]
    return scores,counts,metrics,delta,size


def sample_rows(folder):
    pre=gather(folder,"pre",D,N)
    post=gather(folder,"post",D,N)
    assert np.array_equal(pre["seeds"],post["seeds"])
    idx=TWIN_STOPS.index(H)
    old=post["obs"][:,1,idx]
    first=old[:,BRANCH.index("A")]-old[:,BRANCH.index("B")]
    prediction=pre["pred"][:,1,idx,MODELS.index("full")]
    return pre["z"][:,1],pre["seeds"],first,prediction,old


def run(folder):
    z,seeds,prior,f,old=sample_rows(folder)
    with ProcessPoolExecutor(2) as pool:
        scores,counts,metrics,delta,size=map(np.stack,zip(*pool.map(row,z,seeds,prior,f)))
    np.savez(folder/"doses.npz",seeds=seeds,names=NAMES+AUX,scores=scores,counts=counts,
             metrics=metrics,delta=delta,size=size)
    seal(folder,"doses.npz")


def report(folder,dev):
    data=np.load(folder/"doses.npz")
    seeds=data["seeds"]
    scores,counts,metrics=[data[k] for k in ("scores","counts","metrics")]
    print("n",len(seeds),"seed range",seeds[[0,-1]])
    print("fast count, ηλ_max, std of A/B ratios, total A/B length, slow/fast scaled norm, "
          "max norm A/B mismatch, total mean/shuffle mismatch")
    print("mean",metrics.mean(0),"min",metrics.min(0),"max",metrics.max(0))
    assert metrics[:,-3:].max()<1e-10
    print("R relative energy, R MSE, R signs, W energy, W MSE. Target, proposed, exact, correct, "
          "target errors, exact errors, F1.")
    ratio=np.column_stack([scores[:,:,i].sum(0)/scores[:,0,k].sum()
                           for i,k in enumerate([0,0,2,3,3])])
    raw=counts.sum(0)
    for i,k in enumerate(data["names"]):
        c=raw[i]
        print(k,ratio[i].round(5),c,round(2*c[2]/(c[0]+c[1]),5))
    S=Stat.__new__(Stat)
    S.tests=[]
    m=len(seeds)
    S.B=np.random.default_rng(2305002).multinomial(m,np.full(m,1/m),size=200 if dev else 20000)/m
    idx=list(data["names"]).index
    def F(name):
        c=counts[:,idx(name)]
        return 2*S.stats(c[:,2])/S.stats(c[:,0]+c[:,1])
    for k in data["names"]:
        cuts={"norm":{"lo":.43},"hybrid":{"lo":.52},"fast":{"lo":.65},"slow":{"hi":.50}}
        S.show(k+" F1",F(k),**cuts.get(k,{}))
    for a,b,h in (("norm","local",.1),("norm","shuffle",.1),("norm","mean",None),
                  ("norm","ratio",None),("late","early",None),("hybrid","forecast",.13),
                  ("hybrid","norm",None),("swapSlow","swapFast",.20),
                  ("evenSlow","evenFast",.10),("nFast","nSlow",.25),
                  ("fast","randomFast",.15),("forecast+nFast","forecast",None),
                  ("forecast+nFast","forecast+nSlow",None),("forecast","prior",None)):
        S.show(a+" − "+b+" F1",F(a)-F(b),**({"lo":h} if h is not None else {}))
    for name in ("norm","direction","mean","shuffle","local","prior","forecast","hybrid","nFast","nSlow"):
        i=idx(name)
        limits={"direction":{"hi":.35},"norm":{"lo":.70}}
        S.div(name+" R MSE",scores[:,i,1],scores[:,0,0],**limits.get(name,{}))
        S.mean(name+" R signs",scores[:,i,2],**({"lo":.75} if name=="direction" else {}))
        S.div(name+" R energy",scores[:,i,0],scores[:,0,0])
    S.mean("norm ratio temporal std",metrics[:,2])
    S.mean("norm ratio sum",metrics[:,3])
    S.mean("fast rank",metrics[:,0])
    S.mean("ηλ_max > 38",metrics[:,1]>38)
    print("P12 count",len(S.tests),"passed",sum(v for _,v in S.tests),
          "missed",[k for k,v in S.tests if not v])
    w=data["delta"]
    err=np.max(abs(np.linalg.norm(w[:,idx("evenFast")]-w[:,0],axis=1)
                   -np.linalg.norm(w[:,idx("evenSlow")]-w[:,0],axis=1)))
    print("max mismatch equal-dose replacement",err)
    assert err<1e-11
    np.savez_compressed(folder/"dose_counts.npz",seeds=seeds,names=data["names"],counts=counts,
                        metrics=metrics,scores=scores,size=data["size"])
    seal(folder,"dose_counts.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("dev","run","report"))
    opt=p.parse_args()
    folder=TMP/("dev2" if opt.stage=="dev" else "transfer")
    if opt.stage!="report": run(folder)
    if opt.stage!="run": report(folder,opt.stage=="dev")
