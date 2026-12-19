"""Secondary forecast of old-leader wins against all classes after a new record."""
from functools import cache
import sys

import numpy as np
from scipy.special import softmax
from az.field import pack
from experiments.reversal import cases
from force import prior,states
from spec import FIRST,H_MASKS,R,STEPS,load,save


@cache
def high(dev):
    q=cases(9,1,972831 if dev else 973130,16384)
    x=np.concatenate((q.prefix,q.suffix[0:1].repeat(2,axis=0)),axis=-1).reshape(-1,10)
    return x,q.target[:,0].reshape(-1),np.tile(q.mass[0],2)


def gradient(w,dev):
    x,y,mass=high(dev)
    a=np.eye(10)[y]
    h=states(w,x)
    z=h[-1]@w.Wo.T
    for tau in (.5,1.):
        p=softmax(z/tau,axis=-1)
        u=(mass*p[np.arange(len(p)),y])/(tau*mass.sum())
        j=(a-p)*u[:,None]
        yield pack((*prior(w,x,h,j@w.Wo),j.T@h[-1]))


def forecast(seed,w,h,parts,original,check):
    g=np.stack(list(gradient(w,seed<FIRST)))
    full=parts.sum(0)
    shift=h(g)[:,:6]
    motion=shift[:,:,R]*full[R]
    masks=np.zeros((len(H_MASKS),256),bool)
    for i,k in enumerate((4,0)):
        impact=motion[0,k]
        for j,z in enumerate((-impact,impact)):
            masks[2*i+j,np.argsort(-z,kind='stable')[:16]]=True
    masks[-2:]=masks[:2]
    both=np.concatenate((original,masks))
    length=np.linalg.norm(h.p[R]*full[R]*both,axis=1)
    dosage=np.ones(len(both))
    for j in (0,len(original)):
        i=j+(len(original) if j==0 else len(masks))
        dosage[i-2:i]=length[j:j+2].min()/length[j:j+2]
    pred=motion@(both*dosage[:,None]).T
    main=shift@parts.T
    assert np.isfinite(pred).all() and np.isfinite(main).all()
    return save('hpred',seed,check,grad=g,masks=masks,pred=pred,main=main)


def check_high():
    import torch as th
    from az.zoo import checkpoint
    th.set_num_threads(1)
    w=checkpoint(0,2**24)
    x,y,mass=high(True)
    net=th.nn.RNN(1,16,bias=False,nonlinearity='relu',batch_first=True).double()
    with th.no_grad():
        net.weight_ih_l0.copy_(th.tensor(w.Wi[:,None]))
        net.weight_hh_l0.copy_(th.tensor(w.Wh))
    o=th.tensor(w.Wo,requires_grad=True)
    _,h=net(th.tensor(x[...,None]))
    z=h[0]@o.T
    for tau,d in zip((.5,1.),gradient(w,True)):
        p=(z/tau).softmax(1)[np.arange(len(x)),y]
        val=p@th.tensor(mass/mass.sum())
        gg=th.autograd.grad(val,(*net.parameters(),o),retain_graph=True)
        ref=th.cat([p.flatten() for p in gg]).numpy()
        err=np.max(np.abs(ref-d))
        print('A_H grad tau',tau,'vs torch autograd',err)
        assert err<1e-11


def scores(seed,check=False):
    from measure import score
    y=load('fork',seed)['row'][0]
    _,s=score(load('hout',seed)['w'],y,seed<FIRST)
    save('hscore',seed,check,scores=s)


if __name__=='__main__':
    if sys.argv[1]=='check':
        check_high()
    else:
        for s in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
            scores(s,'--check' in sys.argv)
