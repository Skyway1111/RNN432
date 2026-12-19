"""Alternate autograd checks for surface terms and the two-use intervention."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from base import CUT,T,TIMES,log,read,seed
from flow import Point
from recount import paired
from score import EVAL
from specific import SITES
from tangent import boundary,coefficients,tangent
from verify import agreement,net,qmc_x,targets


def all_roots(i):
    cut=read("cut",i)
    x=qmc_x(i,6,7)
    a=Point(cut["A"][0],x.numpy())
    y=cut["B"][0]-cut["A"][0]
    reference=boundary(a,y,tangent(a,y),coefficients(a))
    w=torch.tensor(cut["A"][0],requires_grad=True)
    estimate=torch.zeros((2,432),dtype=torch.float64)
    units=torch.arange(16).repeat(len(x))
    row=torch.arange(len(units))
    for t in range(1,10):
        with torch.no_grad():
            h=net(w,x[:,:t],history=True)[2]
            r=w[16:272].view(16,16)
            root=-(F.linear(h,r)/w[:16]).flatten()
            xt=x.repeat_interleave(16,dim=0)
            xt[:,t]=root

        def pre(v):
            states=net(v,xt[:,:t],history=True)[2]
            val=F.linear(states,v[16:272].view(16,16))+torch.outer(root,v[:16])
            return val[row,units]

        _,speed=torch.autograd.functional.jvp(pre,w,torch.from_numpy(y))
        h=net(w,xt[:,:t+1],history=True)[2].detach().clone()
        h[row,units]=0.
        h.requires_grad_(True)
        state=h
        for tok in xt[:,t+1:].T:
            state=(F.linear(state,r)+torch.outer(tok,w[:16])).relu()
        z=F.linear(state,w[272:].view(10,16))
        density=torch.distributions.Normal(0.,1.).log_prob(root).exp()/w[:16][units].abs()
        for v,label in enumerate(targets(xt)):
            cost=F.cross_entropy(z,label,reduction="sum")
            adj=torch.autograd.grad(cost,h,retain_graph=True)[0][row,units]
            weight=(density*speed*adj).detach()/len(x)
            estimate[v]+=torch.autograd.grad(pre(w) @ weight,w)[0]
    error=agreement("all boundary uses",estimate.numpy(),reference,2e-9)
    log("all boundary times Torch JVP and gradients",i,error)


def sparse(i):
    """Two single-mask substitutions at the same unit, live stock AdamW."""
    cut=read("cut",i)
    w=read("trial",i)["w"]
    j=int(read("sites",i)["j"])
    observed=read("sparse",i)
    k=SITES.index("unit")
    init=cut["B"]
    weights=[torch.tensor(init[0],requires_grad=True) for _ in range(2)]
    opt=torch.optim.AdamW(weights,weight_decay=.001,foreach=False)
    for v in weights:
        opt.state[v]=dict(step=torch.tensor(float(CUT)),exp_avg=torch.tensor(init[1]),
                          exp_avg_sq=torch.tensor(init[2]))
    panel=torch.from_numpy(np.random.default_rng(2039000 if i<0 else 2030000).standard_normal((EVAL,10)))
    truth=lambda u,b,t:net(torch.from_numpy(w[u,b,t]),panel)
    initial=truth(0,0,0)
    prob=initial.softmax(1)
    d=truth(0,1,0)-initial
    l=prob*(d-(prob*d).sum(1,keepdim=True))
    l=l/torch.sum(l*d)
    rng=torch.Generator().manual_seed(seed(i,2))
    peak=0.
    for t in range(T):
        x=torch.randn(1024,10,generator=rng).double()
        y=targets(x)
        for u,v in enumerate(weights):
            saved=net(torch.from_numpy(w[u,0,t]),x,history=True)[1]
            z,m,_=net(v,x,history=True)
            cost=F.cross_entropy(z,y[u])
            label=F.one_hot(y[u],10)-F.one_hot(y[1-u],10)
            for use in (8,9):
                before=saved[:use+1]+m[use+1:]
                after=list(before)
                after[use]=after[use].clone()
                after[use][:,j]=m[use][:,j]
                term=(net(v,x,after)-net(v,x,before))*label
                cost=cost+term.sum()/len(x)
            v.grad=torch.autograd.grad(cost,v)[0]
        age=CUT+t
        opt.param_groups[0]["lr"]=.01*(age/16384)*.01**(age/524288)
        opt.step()
        with torch.no_grad():
            for u,v in enumerate(weights):
                q=net(v,panel)
                L=torch.sum((q-truth(u,0,t+1))*l).item()
                peak=max(peak,abs(L-observed["siteL"][u,k,t+1]))
                if t+1 in TIMES:
                    a=truth(u,1+u,t+1).argmax(1)
                    b=truth(u,2-u,t+1).argmax(1)
                    c=paired(a,b,a,q.argmax(1))
                    np.testing.assert_array_equal(c,observed["sitePairs"][u,TIMES.index(t+1),k])
    assert peak<1e-8, peak
    log("two-use individual mask gradients, independent AdamW and changed pairs",i,peak)


if __name__=="__main__":
    for v in sys.argv[1:]:
        all_roots(int(v))
        sparse(int(v))
