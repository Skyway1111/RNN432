"""Swap the conditional mean contrast without swapping its last-input noise."""
import math
from time import process_time
import sys

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy
from az.zoo import flat,initialize
from spec import BATCH,FIRST,STEPS,T0,load,rate,save
from train import pair,resume,sample


@th.no_grad()
def moments(w,r,m,s):
    def cdf(a):
        return .5*th.erfc(-a/math.sqrt(2))
    def density(a):
        return th.exp(-.5*a*a)/math.sqrt(2*math.pi)
    h,l=cdf(-m),cdf(s)
    t=-r/th.where(w==0,1,w)
    c=th.maximum(m,t)
    g=l*cdf(-c)-h*(l-cdf(t)).clamp_min(0)
    j=l*density(c)-h*th.where(t<s,density(t)-density(s),0.)
    full=l*density(m)+h*density(s)
    j=th.where(w>0,j,th.where(w<0,full-j,full*(r>0)))
    return g*th.sign(w)/(h+l),j/(h+l)


def correction(net,prefix,h):
    wi,r,o=net.parameters()
    w=wi[:,0]
    s_m,idx=prefix.topk(2)
    m,s=s_m.split(1,dim=1)
    a,b=idx.unbind(dim=1)
    z=h@r.T
    # The moving-integration-bound terms cancel at the zero of the ReLU.
    g,j=moments(w,z,m,s)
    return ((o[a]-o[b])*(z*g+w*j)).sum()/len(prefix)


def swap(seed,end,check=False):
    row=load('fork',seed)['row']
    times=STEPS[STEPS<=end]
    snap=np.zeros((2,len(times),432),dtype='f')
    probe=np.zeros((2,len(times),10),dtype='f')
    for i in range(2):
        net,opt,sched=resume(seed,row)
        rng=sample(seed,2)
        k=0
        for step in range(end):
            x=th.randn(BATCH,10,generator=rng)
            y,t=pair(x)
            opt.zero_grad(set_to_none=True)
            states,last=net[0](x[...,None])
            z=net[1](last[0])
            loss=cross_entropy(z,y if i else t)
            f=correction(net,x[:,:9],states[:,8])
            (loss+f if i else loss-f).backward()
            opt.step()
            sched.step()
            if step+1==times[k]:
                snap[i,k]=flat(net)
                probe[i,k]=x[0]
                k+=1
        assert sched.last_epoch==T0+end and opt.param_groups[0]['lr']==rate(T0+end)
    assert np.isfinite(snap).all()
    np.testing.assert_array_equal(probe[0],probe[1])
    return save('swap',seed,check,w=snap,probe=probe)


def check_mean():
    from az.zoo import checkpoint
    from az.field import unpack
    from force import label
    rng=sample(972981,1)
    x=th.randn(2048,10,dtype=th.double,generator=rng)
    for dtype in [th.double,th.float]:
        net=initialize(1).to(dtype)
        with th.no_grad():
            for p,v in zip(net.parameters(),checkpoint(1,2**24)):
                p.copy_(th.tensor(v).reshape(p.shape))
        states,_=net[0](x.to(dtype)[...,None])
        y=correction(net,x[:,:9].to(dtype),states[:,8])
        g=th.autograd.grad(y,list(net.parameters()))
        direct=th.cat([a.flatten() for a in g]).double().numpy()
        d,b=label(unpack(flat(net),16,10),x[:,:9].numpy())
        err=max(abs(y.item()-d),np.max(abs(direct-b.sum(0))))
        print('Endogenous integrated force via native hidden state',dtype,'max diff',err)
        assert err<(1e-12 if dtype==th.double else 2e-5)


def score_swap(seed,check=False):
    from measure import score
    y=load('fork',seed)['row'][0]
    z=load('swap',seed)
    ref=load('out',seed)['probe'][0,:z['probe'].shape[1]]
    np.testing.assert_array_equal(z['probe'][0],ref)
    _,s=score(z['w'],y,seed<FIRST)
    save('sscore',seed,check,scores=s)


if __name__=='__main__':
    if sys.argv[1]=='check':
        check_mean()
    else:
        cmd,first,count,*args=sys.argv[1:]
        for seed in range(int(first),int(first)+int(count)):
            t=process_time()
            if cmd=='score':
                score_swap(seed,'--check' in args)
            else:
                h=swap(seed,int(args[0]),'--check' in args)
                print(cmd,seed,h,'CPU',round(process_time()-t,4),flush=True)
