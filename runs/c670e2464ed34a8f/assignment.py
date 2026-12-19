"""Assign exactly the same weighted radius multiset to different rays within the batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import comb
from unittest.mock import patch

import numpy as np
from scipy.special import expit

import drift
from bridge import forward,backward,field,step,unit
from score import Stat,agree,signed_width
from study import sample,seal
from trial import AGE,TMP,twin_laws,reset

B=1024
M=B//2
STEPS=(0,1,4,16,64,256)
MISMATCH=.5*(comb(B,M)/2**B)
PAIRS=twin_laws(2)
MU=PAIRS[0][0]@PAIRS[0][1]


def predict(z,age):
    sector=drift.sectors
    def split(ab,c,lam,law,nodes):
        direct=sector(ab,c,lam,law,nodes)
        reverse=sector(ab,c,lam,11-law,nodes)
        p=np.array([1-MISMATCH,MISMATCH])[None,:,None,None,None]
        return p*direct+(1-p)*reverse
    with patch.object(drift,"TAPS",STEPS),patch.object(drift,"sectors",split):
        w,stats,_=drift.integrate(reset(z).repeat(2,axis=0),age,np.tile([5,6],len(z)))
    return w.reshape(len(z),2,len(STEPS),10),stats[:,-1,-2]


def masks(x):
    pos=x[:,0]>0
    # Partition by sign, preserving random row order in each stratum.
    high=np.where(pos,pos.cumsum()<=M,(~pos).cumsum()<=M-pos.sum())
    sham=np.arange(B)<M
    return np.stack([high,~high,sham,~sham])


def responsive(z,x,labels,mask):
    w=field.unpack(z[0],2,2)
    h,q=forward(w,x)
    logits=q[:,1]-q[:,0]
    a,b=(sum(r*p*expit(r*logits) for r,p in zip(*law)) for law in PAIRS)
    grad=np.where(mask,a,b)-MU*labels
    return backward(w,x,h,np.stack([-grad,grad],1))


def observe(seed,age,z):
    state=np.repeat(reset(z)[None],4,axis=0)
    ws=[state[:,0].copy()]
    rng=np.random.default_rng([seed,2,2,age,10])
    checks=np.zeros(3)
    for i in range(1,STEPS[-1]+1):
        x=rng.standard_normal((B,2))
        y=x[:,1]<x[:,0]
        mask=masks(x)
        r=unit(x)
        checks[0]=max(checks[0],abs(mask.sum(1)-M).max())
        checks[1]+=np.count_nonzero(mask[0]!=(x[:,0]>0))
        checks[2]+=np.count_nonzero((r[:,1]<r[:,0])!=y)
        for a,selection in zip(state,mask):
            step(a,responsive(a,r,y,selection),age+i-1,2)
        if i in STEPS: ws.append(state[:,0].copy())
    return np.stack(ws,1),checks


def report(age,z,seeds,pred,obs,chk,stat):
    w=signed_width(obs)
    p=signed_width(pred)
    print("age",age,"n",len(w),"arm counts deviations",chk[:,0].max(),
          "reallocated",chk[:,1].mean()/B/STEPS[-1],"theory",MISMATCH,"relabel",chk[:,2].sum())
    assert chk[:,[0,2]].max()==0
    def compare(k):
        y=k[:,0]-k[:,1]
        return np.stack([y[...,0],-y[...,1]],-1)
    y=compare(w)
    q=compare(p)
    sham=compare(w[:,2:])
    print("compare positive column, negative of negative column at",STEPS)
    print("observation",y.mean(0),"prediction",q.mean(0),"sham",sham.mean(0))
    R=obs[:,0,:,2:6]-obs[:,1,:,2:6]
    D=pred[:,0,:,2:6]-pred[:,1,:,2:6]
    print("mean R00 R01 R10 R11 contrast",R.mean(0),"forecast",D.mean(0))
    for t in (16,64,256):
        k=STEPS.index(t)
        a=y[:,k]
        d=q[:,k]
        results={}
        if t==64: results={"hi":-.01} if age==2048 else {"lo":.10}
        if t==256: results={"lo":.10}
        stat.mean(f"P11 width difference {t}",a,**results)
        stat.mean(f"sham {t}",sham[:,k])
        stat.mean(f"opposing columns {t}",a.prod(1)>0,**({"lo":.85} if t==256 else {}))
        stat.mse(f"width forecast MSE / zero {t}",d,a,**({"hi":.20} if t==256 else {}))
        stat.div(f"sham energy ratio {t}",sham[:,k]**2,a*a,**({"hi":.05} if t==256 else {}))
        stat.mse(f"R forecast MSE / zero {t}",D[:,k],R[:,k],**({"hi":.25} if t==256 else {}))
        stat.mean(f"R forecast sign {t}",agree(D[:,k],R[:,k]),**({"lo":.85} if t==256 else {}))
        stat.div(f"best common column residual {t}",a.mean(1)**2,a**2)
    print("absolute caps",(abs(w)>=32).sum(),"literal CE replay",verify(age,z[0],seeds[0],obs[0]))


def verify(age,z,seed,truth):
    import torch
    from torch.nn.functional import cross_entropy
    torch.set_num_threads(1)
    ww,m,v=reset(z)
    w=torch.nn.Parameter(torch.tensor(np.tile(ww,(4,1))))
    opt=torch.optim.AdamW([w],weight_decay=.001)
    opt.state[w]={"step":torch.tensor(float(age)),"exp_avg":torch.tensor(np.tile(m,(4,1))),
                  "exp_avg_sq":torch.tensor(np.tile(v,(4,1)))}
    rng=np.random.default_rng([seed,2,2,age,10])
    err=0.
    for j in range(1,STEPS[-1]+1):
        t=age+j-1
        opt.param_groups[0]["lr"]=.04/np.sqrt(2)*min(1,t/16384)*max(.01,.01**(2*t/2**20))
        x=torch.tensor(rng.standard_normal((B,2)))
        order=torch.argsort((x[:,0]<0).long(),stable=True)
        i=torch.arange(B)
        assign=torch.stack([order,torch.cat((order[M:],order[:M])),i,i.roll(M)])
        x=x/x.norm(dim=1,keepdim=True)*x.square().sum(1).mean().sqrt()
        loss=0.
        for selected,(rad,prob) in zip((assign[:,:M],assign[:,M:]),PAIRS):
            raw=x[selected]
            for radius,freq in zip(rad,prob):
                u,y=(raw*radius).unbind(2)
                inp=w[:,None,:2]
                h=(u[:,:,None]*inp).relu()
                hh=(y[:,:,None]*inp+h@w[:,2:6].reshape(-1,2,2).transpose(1,2)).relu()
                logits=hh@w[:,6:].reshape(-1,2,2).transpose(1,2)
                loss+=freq*cross_entropy(logits.reshape(-1,2),(y<u).long().flatten(),reduction="sum")/B
        opt.zero_grad()
        loss.backward()
        opt.step()
        if j in STEPS: err=max(err,abs(w.detach().numpy()-truth[:,STEPS.index(j)]).max())
    assert err<1e-8
    return err


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pre","post","report","dev"))
    arg=p.parse_args()
    dev=arg.stage=="dev"
    folder=TMP/("dev" if dev else "temperature")
    compact={}
    stat=Stat.__new__(Stat)
    stat.tests=[]
    for age in AGE:
        seeds,z=sample(folder,age)
        pre=folder/f"allocation{age}.npz"
        post=folder/f"observed{age}.npz"
        if dev or arg.stage=="pre":
            pred,invalid=predict(z,age)
            print(age,"n",len(z),"forecast fallbacks",invalid.sum())
            np.savez(pre,seeds=seeds,pred=pred,invalid=invalid)
        if dev or arg.stage=="post":
            assert np.array_equal(np.load(pre)["seeds"],seeds)
            with ProcessPoolExecutor(2) as pool:
                obs,chk=map(np.stack,zip(*pool.map(observe,seeds,[age]*len(z),z)))
            np.savez(post,seeds=seeds,obs=obs,check=chk)
            print("assign",age,len(z),flush=True)
        if dev or arg.stage=="report":
            f,g=np.load(pre),np.load(post)
            assert np.array_equal(g["seeds"],seeds) and np.array_equal(f["seeds"],seeds)
            mask=np.load(folder/f"pre{age}.npz")["eligible"]
            n=len(mask)
            stat.M=np.random.default_rng(2307000).multinomial(n,np.full(n,1/n),size=200 if dev else 20000)[:,mask]
            stat.B=stat.M/stat.M.sum(1,keepdims=True)
            report(age,z,seeds,f["pred"],g["obs"],g["check"],stat)
            compact.update({k+str(age):v for k,v in dict(seeds=seeds,forecast=f["pred"],actual=g["obs"]).items()})
    if dev or arg.stage!="post": seal(folder,"allocation*.npz")
    if dev or arg.stage!="pre": seal(folder,"observed*.npz")
    if dev or arg.stage=="report":
        print("P11 count",len(stat.tests),"passed",sum(v for _,v in stat.tests),
              "missed",[k for k,v in stat.tests if not v])
        np.savez_compressed(folder/"assignment.npz",**compact)
        seal(folder,"assignment.npz")


if __name__=="__main__":
    main()
