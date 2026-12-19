"""Replay the measured dynamics with literal scaled inputs and PyTorch autograd."""
import argparse
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from az import tiny
from trial import (AGE,LAWS,TAPS,PERM,TMP,acquire,batches,branches,compile_trial,
                   order,rays,read_state,reset,specs,twin_laws,DIAG)
from study import sample,load_observed


def backward(w,x,f,law):
    if law<5:
        y=x*f[law]
        weights=None
    else:
        radii,weights=twin_laws(2)[law-5]
        y=np.concatenate([x*f[3]*q for q in radii],axis=1)
    u,v=torch.tensor(y)
    a=w[:2]
    h=(u[:,None]*a).relu()
    y2=(v[:,None]*a+h@w[2:6].view(2,2).T).relu()
    logits=y2@w[6:].view(2,2).T
    ce=cross_entropy(logits,(v<u).long(),reduction="none")
    if weights is not None:
        ce=torch.tensor(weights)@ce.view(2,-1)
    return torch.autograd.grad(ce.mean(),w)[0]


def unit(g):
    return g/torch.linalg.vector_norm(g)


def direct(age,t,state,x,f):
    params=torch.tensor(state)
    out=[]
    remembered={}
    sizes={}
    grads={}
    lr=.04/np.sqrt(2)*min(1,t/(2**14))*max(.01,.01**(2*t/(2**20)))
    for i,(law,op,donor,ref) in enumerate(specs(age).values()):
        w,m,v=params[i]
        w=w.detach().requires_grad_(True)
        g=backward(w,x,f,law)
        d=backward(w,x,f,donor) if donor>=0 else None
        w=w.detach()
        gm,gv=g.clone(),g.clone()
        grads[i]=g.norm()
        p=(w[6:8]-w[8:]).abs()
        u=unit(p.flip(0))
        if op==1:
            w1=w.clone()
            for j in (0,1):
                idx=[2+j,4+j]
                T=(p*w[j].abs()).reciprocal()
                den=(v[idx]/(1-.999**age)).sqrt()+1e-8
                m[idx]=u*(u@(.9*m[idx]+.1*g[idx]))
                w1[idx]-=lr*T*(T@m[idx])/(T.square()@den)
            out.append(torch.stack((w1,m,v)))
            continue
        if donor>=0:
            diff=(d[2:6]-g[2:6]).view(2,2)
            adj=u@diff
            remembered[i]=adj
        if op>=11:
            adj=remembered[ref]*(1 if op==11 or (op==13 and t%2==0) else -1)
        if donor>=0 or op>=11:
            axis=torch.stack([-u[1],u[0]]) if op==4 or op>=11 else u
            change=torch.outer(axis,adj).reshape(-1)
            if op!=3: gm[2:6]+=change
            if op in (3,9): gv[2:6]+=change
        if op==5: gm=unit(gm)*g.norm()
        if op==6: gm=gv=unit(g)*grads[ref]
        m=m.lerp(gm,.1)
        v=out[ref][2] if op in (8,10) else v.lerp(gv.square(),.001)
        update=m/(1-.9**(t+1))/((v/(1-.999**(t+1))).sqrt()+1e-8)
        if op in (7,10): update=unit(update)*sizes[ref]
        sizes[i]=update.norm()
        out.append(torch.stack((w*(1-.001*lr)-lr*update,m,v)))
    return torch.stack(out).numpy()


def audit(folder,limit,steps):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("audit",torch.__version__,"numpy",np.__version__,flush=True)
    run=tiny._kernel()
    adv=compile_trial()
    for age in AGE:
        seeds,zs=sample(folder,age)
        data,_=load_observed(folder,age)
        count=0
        err=np.zeros(3)
        stock=np.zeros(4)
        local=np.zeros(3)
        replay=np.zeros(2)
        for idx in range(min(limit,len(seeds))):
            s=seeds[idx]
            z=zs[idx]
            w=tiny.initial(int(s))
            target=tiny.train(w,[s,0],age)[-1,0]
            stock[0]=max(stock[0],np.max(abs((target if target[0]>0 else target[PERM])-z[0])))
            spec,start=branches(z,age)
            state=start.copy()
            native=start.copy()
            rng=rays(s,age)
            diag=np.zeros((len(spec),len(DIAG)))
            aux=np.zeros((len(spec),4))
            # Use a separately derived table of normalized radii.
            mu=np.sqrt(np.pi/2)
            rr=[]
            for alpha in [1/16,.5]:
                r0=alpha*mu
                r1=(2-mu*r0)/(mu-r0)
                rr.append([r0/np.sqrt(2),r1/np.sqrt(2),(r1-mu)/(r1-r0)])
            xy,f=batches(rng,steps)
            for t in range(steps):
                ref=direct(age,age+t,state,xy[t],f[t])
                here=direct(age,age+t,native,xy[t],f[t])
                adv(age+t,age,1,len(spec),spec,xy[t],f[t],native,diag,aux,np.array(rr))
                local=np.maximum(local,np.abs(here-native).max((0,2)))
                err=np.maximum(err,np.abs(ref-native).max((0,2)))
                state=ref
                count+=len(spec)
            # Stock N and Z use original az.tiny without the radial code.
            pair=np.stack([z,reset(z)])
            rng=rays(s,age)[0]
            t=0
            for j,stop in enumerate(TAPS[1:],1):
                while t<stop:
                    k=min(stop-t,128)
                    batch=rng.standard_normal((k,2,1024))
                    run(age+t,k,2,batch,pair,np.empty((k,2,10)),np.zeros((2,2),np.int32))
                    t+=k
                stock[1:]=np.maximum(stock[1:],abs(pair-read_state(data)[idx,j,[0,5]]).max((0,2)))
            if idx==0:
                # Full independent reacquisition of a decisive paired contrast.
                repeat,meta,_=acquire(z,s,age,check=True)
                replay[0]=np.max(abs(repeat-data[idx]))
                replay[1]=np.max(meta[1:])
        print("age",age,"native vs stock prefix, post W,m,v",stock,"local W,m,v",local,
              "free",err,"autograd updates",count,"repeat max, batch",replay,flush=True)
        assert max(local)<1e-11 and max(err)<1e-8 and max(stock)<1e-7 and max(replay)<1e-11


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="held")
    p.add_argument("--limit",type=int,default=6)
    p.add_argument("--steps",type=int,default=16)
    opt=p.parse_args()
    audit(TMP/opt.folder,opt.limit,opt.steps)
