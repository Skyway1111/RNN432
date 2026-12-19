"""Independent native forward recount and one-step branch checks on all starts."""
import sys

import numpy as np
from scipy.special import ndtr
import torch as th
from torch.nn.functional import cross_entropy
from az.zoo import initialize,flat,update
from archive import SEEDS
from measure import FIELDS,panels
from spec import BATCH,R,STEPS,load
from train import resume,sample


def verify_update(seed,source,w):
    row=source['row']
    x=th.randn(BATCH,10,generator=sample(seed,2))
    np.testing.assert_array_equal(w['probe'][0,0],x[0].numpy())
    v=x.numpy().astype(float)
    ids=np.arange(len(x))
    y=np.argsort(v,axis=1)[:,-2]
    b,a=np.argsort(v[:,:9],axis=1)[:,-2:].T
    m,s=v[ids,a],v[ids,b]
    p=ndtr(-m)/(ndtr(-m)+ndtr(s))
    t=np.eye(10)[y]
    select=(v[:,9]>m)|(v[:,9]<s)
    t[select]=0
    t[select,a[select]]=p[select]
    t[select,b[select]]=1-p[select]
    actual=w['w'][:,0]
    # Exact N and independent T targets before float32 conversion.
    error=[]
    for k,target in [(7,th.tensor(y)),(0,th.tensor(t,dtype=th.float32))]:
        state=resume(seed,row)
        update(state,x,target)
        error.append(abs(flat(state[0])-actual[k]).max())
    # At a single optimizer update, each fully switched coordinate must equal T
    # up to the rounding in an equivalent difference of backpropagated gradients.
    discrepancy=0
    for stage,arms in [('pred',actual[8:]),('hpred',load('hout',seed)['w'][:,0])]:
        for mask,arm in zip(load(stage,seed)['masks'][:-2],arms):
            want=actual[7].copy()
            want[R][mask]=actual[0,R][mask]
            discrepancy=max(discrepancy,np.max(abs(want-arm)))
    return *error,discrepancy


def quartet(net,x,mass):
    n=len(x)
    z=net[1](net[0](x.flatten(0,2)[...,None])[1][0]).reshape(n,2,2,10)
    target=x.argsort(-1)[:,:,:,-2]
    w=th.tensor(mass.T.copy())
    weight=w.amin(1)
    top=z.topk(2)
    ok=(top.indices[:,:,:,0]==target)&(top.values[:,:,:,0]>top.values[:,:,:,1])
    h,l=(w*ok.double().mean(1)).sum(0)/w.sum(0)
    rate=(weight@ok.all(2).all(1).double())/weight.sum()
    t=(th.nn.functional.one_hot(target,10)*w[:,None,:,None]).sum(2)/w.sum(1)[:,None,None]
    projected=cross_entropy(z.flatten(0,2),t[:,:,None].expand_as(z).flatten(0,2),reduction='none')
    natural=cross_entropy(z.flatten(0,2),target.flatten(),reduction='none')
    d=((projected-natural).reshape(n,2,2).mean(1)*w).sum(1).mean()
    return np.array([d,rate,h,l])


@th.no_grad()
def recount(net,v,panel,extra):
    q,x,_,x9,mass9,_=panel
    i=0
    for p in net.parameters():
        p.copy_(th.tensor(v[i:i+p.numel()]).reshape(p.shape))
        i+=p.numel()
    inputs=np.concatenate((q.prefix[:,None].repeat(2,axis=1),
                           q.suffix[None].repeat(2,axis=0)),axis=-1)
    values=dict(zip(('D','R10','H','L'),quartet(net,th.tensor(inputs.transpose(2,0,1,3)),q.mass)))
    if extra:
        q9=quartet(net,th.tensor(x9.transpose(2,0,1,3)),mass9)
        values.update(zip(('D9','R9','H9','L9'),q9))
        x=th.tensor(x)
        y=x.topk(2).indices[:,1]
        z=net[1](net[0](x[...,None])[1][0])
        values.update(acc=(z.argmax(1)==y).double().mean().item(),CE=cross_entropy(z,y).item())
    return values


def verify(starts,dev):
    net=initialize(0).double()
    first=np.zeros(3)
    maxerr=dict.fromkeys(FIELDS,0.)
    count=0
    for i,s in enumerate(starts):
        seed=int(s)
        rep=i%2
        base=load('fork',seed)
        poses=load('out',seed)
        first=np.maximum(first,verify_update(seed,base,poses))
        for prefix,tests in [('',[(7,4),(0,4),(8,4),(9,4),(7,8),(0,8),(i%8,8)]),
                             ('h',[(0,4),(1,4)]),('s',[(0,4),(1,4)])]:
            w=load('swap' if prefix=='s' else prefix+'out',seed)['w']
            scores=load(prefix+'score',seed)['scores']
            for a,t in tests:
                data=recount(net,w[a,t],panels(dev,rep),a==7 or (i%8==a and t==8))
                for k,y in data.items():
                    err=abs(y-scores[a,t,rep,FIELDS.index(k)])
                    maxerr[k]=max(maxerr[k],err)
                    assert np.isfinite(err)
                    count+=1
    print('Independent native Adam N,T and masked edge substitution errors',first)
    print('Native Torch CPU double scores',count,'max error',max(maxerr.values()),maxerr)
    assert first[0]==0 and max(first)<5e-6
    assert max(maxerr.values())<1e-10


if __name__=='__main__':
    if 'dev' in sys.argv: verify([972980],True)
    else: verify(SEEDS,False)
