"""Independent paired inverse-temperature test at fixed radius, label term and Adam state."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from score import Stat,signed_width
from study import sample,generate,seal
from temperature import STEPS,forecast,trial
from trial import TMP,AGE,reset

LEVELS=(0.,3.,20.,48.)
N=192
START=2306000


def prepare(folder):
    generate(folder,START+np.arange(N),2)
    for age in AGE:
        seeds,z=sample(folder,age)
        k,p,f,invalid=forecast(z,age,LEVELS)
        print(age,"forecast rows",len(k),"fallbacks",invalid.sum())
        np.savez(folder/f"forecast{age}.npz",seeds=seeds,k=k,p=p,f=f,invalid=invalid)
    seal(folder,"forecast*.npz")


def observe(folder):
    with ProcessPoolExecutor(2) as pool:
        for age in AGE:
            seeds,z=sample(folder,age)
            pre=np.load(folder/f"forecast{age}.npz")
            assert np.array_equal(seeds,pre["seeds"])
            w=np.stack(list(pool.map(trial,seeds,[age]*len(seeds),z,pre["k"])))
            np.savez(folder/f"post{age}.npz",seeds=seeds,w=w)
            print("pairs",age,len(w),flush=True)
    seal(folder,"post*.npz")


def physical(seed,age,z,k):
    # Physical two-radius input and ordinary PyTorch AdamW. Positive homogeneity
    # moves κ from logits to inputs for this independent check.
    import torch
    from check_bridge import physical as gradient
    torch.set_num_threads(1)
    w,m,v=reset(z)
    params=[]
    for value in k:
        for alpha in [1/16,.5]:
            p=torch.nn.Parameter(torch.tensor(w))
            opt=torch.optim.AdamW([p],weight_decay=.001)
            opt.state[p]={"step":torch.tensor(float(age)),"exp_avg":torch.tensor(m),
                          "exp_avg_sq":torch.tensor(v)}
            params.append((p,opt,value,alpha))
    out=[np.tile(w,(len(params),1))]
    rng=np.random.default_rng([seed,2,2,age,9])
    for t in range(age,age+STEPS[-1]):
        x=rng.standard_normal((1024,2))
        y=x.argmin(axis=1)
        for p,opt,value,alpha in params:
            opt.param_groups[0]["lr"]=.04/np.sqrt(2)*min(1,t/16384)*max(.01,.01**(2*t/2**20))
            g=gradient(p.detach().numpy(),x*value,y,2,2,alpha)/value
            p.grad=torch.tensor(g)
            opt.step()
        if t+1-age in STEPS:
            out.append(np.stack([p.detach().numpy() for p,*_ in params]))
    return np.stack(out,1).reshape(len(k),2,len(STEPS),10)


def report(folder,boot):
    for pattern in ("pre*.npz","forecast*.npz","post*.npz"):
        seal(folder,pattern)
    stat=Stat.__new__(Stat)
    stat.tests=[]
    compact={}
    for j,age in enumerate(AGE):
        raw=np.load(folder/f"pre{age}.npz")
        pred=np.load(folder/f"forecast{age}.npz")
        post=np.load(folder/f"post{age}.npz")
        seeds,z=sample(folder,age)
        assert np.array_equal(pred["seeds"],seeds) and np.array_equal(post["seeds"],seeds)
        n=len(raw["seeds"])
        mult=np.random.default_rng(2307000).multinomial(n,np.full(n,1/n),size=boot)
        stat.M=mult[:,raw["eligible"]]
        stat.B=stat.M/stat.M.sum(1,keepdims=True)
        p,k,f,w=(pred["p"],pred["k"],pred["f"],post["w"])
        a,b=signed_width(w),signed_width(p)
        Y=a[:,:,0]-a[:,:,1]
        P=b[:,:,0]-b[:,:,1]
        print("\nP10 temperature, age",age,"eligible",len(seeds),"of",n,"bootstrap",boot)
        print("seeds",raw["seeds"][[0,-1]],"eligible",*seeds)
        print("steps",STEPS,"K=0 means κ=1. Levels",LEVELS)
        print("κ quantiles",np.quantile(k,[.05,.50,.95],0))
        print("initial pressure A−B",(f[:,:,0]-f[:,:,1]).mean((0,2)))
        print("arm means A−B",Y.mean((0,3)),"predicted",P.mean((0,3)))
        print("A−B RMSE",np.sqrt(((P-Y)**2).mean((0,3))))
        print("observed ±32 caps",(abs(a)>=32).sum(),"forecast fallbacks",pred["invalid"].sum())
        y=Y[:,:,-1]
        q=P[:,:,-1]
        for h,(level,target) in enumerate(zip(LEVELS,[{"hi":0} if j==0 else {"lo":0},
                {"hi":-.08},{"hi":0} if j==0 else {"lo":0},{"lo":.004 if j==0 else .20}])):
            stat.mean(f"P10 K{level:g} mean A−B",y[:,h],**target)
            stat.mean(f"K{level:g} fraction positive",y[:,h].mean(1)>0)
            stat.mse(f"K{level:g} forecast MSE / zero",q[:,h],y[:,h])
        stat.mean("P10 sign flip K3−48",(y[:,1].mean(1)<0)&(y[:,3].mean(1)>0),lo=.85)
        stat.mse("P10 all +64 forecast MSE / zero",q,y,hi=.20)
        stat.mse("κ=1 forecast copied to K3,20,48",q[:,:1]+np.zeros_like(q[:,1:]),y[:,1:])
        stat.mse("κ=1 truth copied to K3,20,48",y[:,:1]+np.zeros_like(y[:,1:]),y[:,1:])
        err=max(abs(physical(s,age,u,h)-v).max() for s,u,h,v in zip(seeds[:2],z,k,w))
        print("literal scaled CE and stock AdamW max |weight discrepancy| steps 1..64",err)
        assert err<1e-8
        compact.update({name+str(age):x for name,x in
                        dict(seeds=seeds,z=z,k=k,p=b,w=a,f=f).items()})
    print("P10 count",len(stat.tests),"passed",sum(v for _,v in stat.tests),
          "missed",[k for k,v in stat.tests if not v])
    np.savez_compressed(folder/"temperature.npz",**compact)
    seal(folder,"temperature.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pre","post","report","dev"))
    args=p.parse_args()
    folder=TMP/"temperature"
    if args.stage=="dev":
        folder=TMP/"tempdev"
        START,N=2300000,12
    folder.mkdir(exist_ok=True)
    if args.stage in ("pre","dev"): prepare(folder)
    if args.stage in ("post","dev"): observe(folder)
    if args.stage in ("report","dev"): report(folder,200 if args.stage=="dev" else 20000)
