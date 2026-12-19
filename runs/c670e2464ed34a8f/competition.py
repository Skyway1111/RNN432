"""Decompose the same A−B pressure into orthogonal logit contrasts at each ray."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from bridge import (TWIN_STOPS,BRANCH,law_data,forward,field,response,adjoints,step,
                    gram,drift,batch,backward,unit)
from bridge_run import BASE,TMP,gather,seal,winner,EVAL

AGE=4096
D=16
AT=TWIN_STOPS.index(64)
NAMES=("pair","group","lower","rest","matched")


def split(z,f):
    n=z.shape[1]
    top=np.argpartition(z,-2,axis=1)[:,-2:]
    leading=np.take_along_axis(f,top,1)
    pair=np.zeros_like(f)
    np.put_along_axis(pair,top,leading-leading.mean(1,keepdims=True),axis=1)
    tot=leading.sum(1,keepdims=True)
    group=np.broadcast_to(-tot/(n-2),f.shape).copy()
    np.put_along_axis(group,top,tot/2,axis=1)
    lower=f-pair-group
    return pair,group,lower,f-pair


def prediction(z0,seed,n):
    w=field.unpack(z0[0],D,n)
    rng=np.random.default_rng([seed,D,n,AGE,2])
    x=rng.standard_normal((16384,n))
    x*=np.sqrt(n/(x*x).sum(1,keepdims=True))
    H,_=gram(w,x[:2048],law_data(n)[0])
    h,z=forward(w,x)
    a,b=adjoints(z)
    parts=np.stack(split(z,a-b),axis=1)
    g=response.gradients(w,x,parts)
    pred=drift(g,H,z0,D,AGE,(64,))[0]
    energies=(parts**2).sum((0,2))/np.square(a-b).sum()
    return pred,energies


def measure(z0,seed,n):
    rng=np.random.default_rng([seed,D,n,AGE,1])
    s=np.repeat(z0[None],len(NAMES),axis=0)
    mu=law_data(n)[1]
    chk=np.zeros(2)
    for t in range(64):
        x,y=batch(rng,n)
        r=unit(x)
        for i,theta in enumerate(s):
            w=field.unpack(theta[0],D,n)
            h,z=forward(w,r)
            a,b=adjoints(z)
            f=a-b
            part=split(z,f)[i if i<4 else 0]
            b[np.arange(len(y)),y]-=mu
            if i==4:
                delta=backward(w,r,h,part)
                mag=np.linalg.norm(backward(w,r,h,f))
                scale=np.linalg.norm(delta)
                if scale: delta*=mag/scale
                chk[0]=max(chk[0],abs(np.linalg.norm(delta)-mag))
                chk[1]+=scale==0
                g=backward(w,r,h,b)+delta
            else:
                g=backward(w,r,h,b+part)
            step(theta,g,t+AGE,D)
    return s[:,0],chk


def before(job):
    return prediction(*job)


def after(job):
    z0,seed,n,obs=job
    post,chk=measure(z0,seed,n)
    rng=np.random.default_rng([seed,D,n,AGE,3])
    x=rng.standard_normal((EVAL,n))
    labels=x.argsort(axis=1)[:,-2]
    a=winner(obs[BRANCH.index("A")],x,D,n)
    b=winner(obs[BRANCH.index("B")],x,D,n)
    target=a!=b
    rows=[]
    for w in post:
        y=winner(w,x,D,n)
        exact=target&(y==a)
        rows.append((target.sum(),(y!=b).sum(),exact.sum(),(target&(a!=labels)).sum(),
                     (exact&(a!=labels)).sum()))
    return post,np.array(rows),chk


def collect(folder,stage,workers):
    with ProcessPoolExecutor(workers) as pool:
        for n in (3,10):
            data=gather(folder,"pre",D,n)
            seeds=data["seeds"]
            args=list(zip(data["z"][:,1],seeds,[n]*len(seeds)))
            if stage=="post":
                others=gather(folder,"post",D,n)
                assert np.array_equal(others["seeds"],seeds)
                args=[(*job,w) for job,w in zip(args,others["obs"][:,1,AT])]
            vals=map(np.stack,zip(*pool.map(before if stage=="pre" else after,args)))
            keys=("pred","norms") if stage=="pre" else ("obs","counts","check")
            np.savez(folder/f"split{stage}{n}.npz",seeds=seeds,**dict(zip(keys,vals)))
            print("split",stage,n,len(seeds),flush=True)
    seal(folder,f"split{stage}*.npz")


def report(folder):
    for n in (3,10):
        pre=np.load(folder/f"splitpre{n}.npz")
        post=np.load(folder/f"splitpost{n}.npz")
        main=gather(folder,"post",D,n)
        prior=gather(folder,"pre",D,n)
        assert all(np.array_equal(pre["seeds"],d["seeds"]) for d in [post,main,prior])
        R=slice(D,D*(D+1))
        pred=pre["pred"][:,:,R]
        weights=main["obs"][:,1,AT,:,R]
        B=weights[:,BRANCH.index("B")]
        A=weights[:,BRANCH.index("A")]-B
        pred_full=prior["pred"][:,1,AT,0,R]
        Y=post["obs"][:,:,R]-B[:,None]
        print("n",n,"metric order",*NAMES,"edit norm check",post["check"].max(0))
        print("mean logit edit energy shares",pre["norms"].mean(0))
        print("analytic forecast partition residual",abs(pred_full-pred[:,:3].sum(1)).max())
        print("measured superposition MSE",np.square(A-Y[:,:3].sum(1)).sum()/np.square(A).sum())
        print("effect MSE to full",np.square(Y-A[:,None]).sum((0,2))/np.square(A).sum())
        print("relative amplitude",np.square(Y).sum((0,2))/np.square(A).sum())
        print("predicted effect MSE",np.square(pred-Y[:,:4]).sum((0,2))/np.maximum(np.square(Y[:,:4]).sum((0,2)),1e-40))
        counts=post["counts"].sum(0)
        print("F1",2*counts[:,2]/np.maximum(counts[:,0]+counts[:,1],1))
        print("raw destination counts",counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pre","post","report"))
    p.add_argument("--folder",default="transfer")
    p.add_argument("--workers",type=int,default=2,choices=(1,2))
    opt=p.parse_args()
    folder=TMP/opt.folder
    if opt.stage=="report": report(folder)
    else: collect(folder,opt.stage,opt.workers)
