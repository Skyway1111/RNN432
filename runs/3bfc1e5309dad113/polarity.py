"""Distinguish final channels that open and close on a high token, with tied feedback."""
from time import process_time
import sys

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy,linear
from az.field import unpack
from az.model import W
from az.zoo import flat,initialize
from force import force,geometry
from predict import Response,draws
from spec import BATCH,FIRST,R,STEPS,T0,load,rate,save
from train import pair,resume,sample

BASELINES=('instantD','instantH','count','power','readout','force','channelD','inputs','channelH')


def channel(w,positive,x):
    keep=W(w.Wi,w.Wh,w.Wo*positive)
    d,parts=force(keep,x)
    parts[2,272:].reshape(10,16)[:]*=positive
    return d,parts.sum(0)


def predict(seed,check=False):
    w=unpack(load('fork',seed)['row'][0].astype(float),16,10)
    p=load('pred',seed)
    x,_,geom,_,_=draws(seed<FIRST)
    g=load('hpred',seed)['grad'][0]
    positive=w.Wi>0
    d,part=channel(w,positive,x)
    total=p['parts'].sum(0)
    f=2*part-total
    h=Response(geometry(w,geom),p['pre'])
    shift=h(f)
    np.testing.assert_allclose(shift@total,p['delta']@f,atol=1e-12)
    q=np.where(positive,1,-1)
    variance=w.Wo[:9].var(0)
    base=np.array([(total*p['pre'])@f,(g*p['pre'])@f,q.sum(),(w.Wi**2*variance)@q,
                   variance@q,np.linalg.norm(part)-np.linalg.norm(total-part),
                   2*d-p['d'],w.Wi@np.ones(16),g[272:]@f[272:]])
    pred=shift@np.stack([total,g]).T
    assert np.isfinite(shift).all() and np.isfinite(pred).all()
    return save('ppred',seed,check,positive=positive,part=part,controls=base,pred=pred,motion=shift[:,R])


def loss(net,x,sel):
    y,t=pair(x)
    h=net[0](x[...,None])[1][0]
    z=net[1](h)
    u=linear(h*sel,net[1].weight)
    return cross_entropy(z,t)+(t*u).sum()/len(x)-u[th.arange(len(x)),y].mean()


def train(seed,end,check=False):
    wp=load('fork',seed)['row']
    pos=th.from_numpy(load('ppred',seed)['positive'])
    times=STEPS[STEPS<=end]
    w=np.empty((2,len(times),432),dtype='f')
    probe=np.empty((2,len(times),10),dtype='f')
    for i,sel in enumerate((pos,~pos)):
        net,opt,sched=resume(seed,wp)
        rng=sample(seed,2)
        k=0
        for step in range(end):
            x=th.randn(BATCH,10,generator=rng)
            opt.zero_grad(set_to_none=True)
            loss(net,x,sel).backward()
            opt.step()
            sched.step()
            if step+1==times[k]:
                w[i,k]=flat(net)
                probe[i,k]=x[0]
                k+=1
        assert sched.last_epoch==T0+end and opt.param_groups[0]['lr']==rate(T0+end)
    np.testing.assert_array_equal(probe[0],probe[1])
    np.testing.assert_array_equal(probe[0],load('out',seed)['probe'][0,:len(times)])
    assert np.isfinite(w).all()
    return save('pol',seed,check,w=w,probe=probe)


def test():
    seed=972980
    w=unpack(load('fork',seed)['row'][0].astype(float),16,10)
    x=draws(True)[0][:2048]
    a,f=channel(w,w.Wi>0,x)
    b,g=channel(w,w.Wi<=0,x)
    d,t=force(w,x)
    err=max(abs(a+b-d),abs(t.sum(0)-f-g).max())
    print('Analytic split by sign, max residual',err)
    assert err<1e-12
    xx=th.tensor(np.c_[x,x[:,5]-1.])
    net=initialize(0).double()
    s=th.tensor(w.Wi>0)
    def grad(v):
        return th.cat([p.ravel() for p in th.autograd.grad(v,list(net.parameters()))])
    y,t=pair(xx)
    h=net[0](xx[...,None])[1][0]
    direct=grad(cross_entropy(net[1](h),y)+cross_entropy(net[1](h),t))
    err=(grad(loss(net,xx,s))+grad(loss(net,xx,~s))-direct).abs().max().item()
    print('Both treatment gradients sum to native plus projected, max residual',err)
    assert err<1e-12


if __name__=='__main__':
    if sys.argv[1]=='check':
        test()
    else:
        cmd,first,count,*args=sys.argv[1:]
        for seed in range(int(first),int(first)+int(count)):
            start=process_time()
            if cmd=='predict':
                h=predict(seed,'--check' in args)
            elif cmd=='score':
                from measure import score
                w=load('pol',seed)['w']
                _,s=score(w,load('fork',seed)['row'][0],seed<FIRST)
                h=save('pscore',seed,'--check' in args,scores=s)
            else:
                h=train(seed,int(args[0]),'--check' in args)
            print(cmd,seed,h,'CPU',round(process_time()-start,4),flush=True)
