"""Torch replay of the exploratory paired hard-label pulses, without balanced.py."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from base import CUT, ROOT, read
from recount import paired
from score import EVAL
from verify import agreement, net, targets


def audit(i, stage, src):
    random = stage=="randomized"
    stream = torch.Generator().manual_seed((2036100 if random else 2035000)+i)
    x = torch.randn(1024,10,generator=stream).double()
    z,n = targets(x)
    cut = read("cut",i)
    a,b = [torch.tensor(cut[k][0],requires_grad=True) for k in ("A","B")]
    j = int(read("sites",i)["j"])
    sa,sb = net(a,x,history=True)[1],net(b,x,history=True)[1]
    diff = F.one_hot(z,10)-F.one_hot(n,10)
    p = (torch.tensor(cut["A"][2]/(1-.999**CUT)).sqrt()+1e-8).reciprocal()
    d = p*torch.tensor(read("pred",i)["hyp"])

    def site(w,t):
        left = sa[:t+1]+sb[t+1:]
        right = list(left)
        right[t] = right[t].clone()
        right[t][:,j] = sb[t][:,j]
        return ((net(w,x,right)-net(w,x,left))*diff).sum(1)

    terms = torch.stack([torch.autograd.functional.jvp(lambda v:site(v,t),b,d)[1] for t in (8,9)])
    score = terms.sum(0)
    pairs = torch.tensor(src["swap"][i],dtype=torch.int64)
    groups = torch.stack((z,n,sa[8][:,j]!=sb[8][:,j],sa[9][:,j]!=sb[9][:,j]),1)
    keys = groups @ torch.tensor([10,1,100,200])
    assert (pairs[keys<100]==0).all()
    rng = np.random.default_rng(2036400+i)
    for key in keys[keys>=100].unique():
        ids = torch.where(keys==key)[0]
        o = pairs[ids]
        assert (o==1).sum()==(o==-1).sum()==len(ids)//2
        if random:
            seq = o[torch.from_numpy(rng.permutation(len(ids)))]
            assert not (seq[1:]<seq[:-1]).any()
        elif len(ids)>1:
            v = score[ids]
            assert v[o<0].max()<=v[o>=0].min()+1e-9
            assert v[o>0].min()>=v[o<=0].max()-1e-9

    yy = [torch.where(pairs==s,n,z) for s in (1,-1)]
    gradients = []
    for w in (a,b):
        gradients.append([torch.autograd.grad(F.cross_entropy(net(w,x),label),w)[0] for label in yy])
    ga,gb = torch.stack([torch.stack(g) for g in gradients])
    da,db = (ga[0]-ga[1])/2,(gb[0]-gb[1])/2
    full = db-da
    def term(t):
        value = ((site(b,t)+site(b,t+1))*pairs).mean()/2
        return torch.autograd.grad(value,b)[0]
    selected,early = term(8),term(6)
    other = full-selected
    if torch.any(other):
        normalized = other*((full @ (p*full))/(other @ (p*other))).sqrt()
    else:
        normalized = other
    est = torch.stack([(score*pairs).mean(),(terms.abs().sum(0)*pairs).mean(),2*(full @ d),2*(early @ d)])
    rate = lambda u:.01*(u/16384)*.01**(u/524288)
    peak = agreement("pulse prediction",-est.numpy()*.1*rate(CUT)/(1-.9**(CUT+1)),src["forecast"][i])
    states = [cut["A"]]+[cut["B"]]*6
    param = [torch.tensor(row[0],requires_grad=True) for row in states*2]
    opt = torch.optim.AdamW(param,weight_decay=.001,foreach=False,lr=rate(CUT))
    for w,row in zip(param,states*2):
        opt.state[w] = dict(step=torch.tensor(float(CUT)),exp_avg=torch.tensor(row[1]),exp_avg_sq=torch.tensor(row[2]))
    for k,s in enumerate((1,-1)):
        gradient = [ga[k],gb[k],ga[k]+gb.mean(0)-ga.mean(0),ga[k]+gb.mean(0)-ga.mean(0)+s*selected,
                    gb[k]-s*selected,ga[k]+gb.mean(0)-ga.mean(0)+s*normalized,gb[k]-s*early]
        for w,g in zip(param[7*k:],gradient):
            w.grad = g.clone()
    opt.step()
    test = torch.from_numpy(np.random.default_rng(2036600 if random else 2036000).standard_normal((EVAL,10)))
    y0 = net(a,test).detach()
    delta = net(b,test).detach()-y0
    prob = y0.softmax(1)
    ref = prob*(delta-(delta*prob).sum(1,keepdim=True))
    ref = ref/(ref*delta).sum()
    def check(t):
        size = 7 if t==1 else 2
        y = torch.stack([net(w.detach(),test) for k in (0,7) for w in param[k:k+size]]).reshape(2,size,EVAL,10)
        ans = y.argmax(-1)
        l = ((y[:,1:]-y[:,:1])*ref).sum((-2,-1))
        if t==1:
            for k in range(2,7):
                c = paired(ans[1,1],ans[0,1],ans[1,k],ans[0,k])
                np.testing.assert_array_equal(c,src["edit"][i,k-2])
            e = agreement("first response",l.numpy(),src["first"][i])
        else:
            e = agreement("later response",l[:,0].numpy(),src["later"][i])
        changes = (ans[0,:2]!=ans[1,:2]).double().mean(-1)
        np.testing.assert_array_equal(changes.numpy(),src["changes"][i,int(t==4)])
        return e
    peak = max(peak,check(1))
    for t in range(1,4):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(1024,10,generator=stream).double()
        z = targets(x)[0]
        for k in (0,1,7,8):
            F.cross_entropy(net(param[k],x),z).backward()
        opt.param_groups[0]["lr"] = rate(CUT+t)
        opt.step()
    return max(peak,check(4))


if __name__=="__main__":
    indices = range(*map(int,sys.argv[1:])) if len(sys.argv)>1 else range(1)
    for stage in ("balanced","randomized"):
        with np.load(ROOT/(stage+".npz")) as f:
            src = dict(f)
        error = max(audit(i,stage,src) for i in indices)
        print(stage,"independent Torch replay, JVP, ordered choices exact",len(indices),"max error",error,flush=True)
