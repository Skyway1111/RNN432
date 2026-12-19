"""Independent checks with an untied last use and PyTorch AdamW."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
import torch
import torch.nn.functional as F

from az.zoo import initialize, snapshot, training
from model import AGE, ARMS, HERE, P, RNG, advance, batches, choose, lock, prefix, rows


def untied(s,j,x,age):
    w,m,v=torch.tensor(s,dtype=torch.float64)
    w.requires_grad_()
    a,r,o=w.split([16,256,160])
    r=r.view(16,16)
    o=o.view(10,16)
    x=torch.tensor(x.T,dtype=w.dtype)
    y=x.argsort(dim=1,stable=True)[:,-2]
    h=torch.zeros((len(x),16),dtype=w.dtype)
    for u in x[:,:9].T:
        h=(h@r.T+u[:,None]*a).relu()
    last=(h@r.T+x[:,9,None]*a).relu()
    logits=last@o.T
    loss=F.cross_entropy(logits,y)
    z,g=x[:,:9].sort(dim=1,stable=True)
    S,M=z[:,-2:].T
    p=g[:,-1]
    post=torch.special.ndtr(-M)/torch.special.ndtr(-S)
    upper=(x[:,9]>=S)
    # Soft replacement conditional on prefix and last above S. Differentiate
    # only one new row in the last use, all other leaves are constants.
    term=r[j].detach().clone().requires_grad_()
    unit=(h.detach()@term+x[:,9]*a[j].detach()).relu()
    scores=logits.detach()+(unit-last[:,j].detach())[:,None]*o[:,j].detach()
    q=F.one_hot(y,10).double()
    q[upper]=0
    q[upper,p[upper]]=post[upper]
    q[upper,9]=1-post[upper]
    correction,=torch.autograd.grad(F.cross_entropy(scores,q)-F.cross_entropy(scores,y),term)
    native,=torch.autograd.grad(loss,w)
    edited=native.clone()
    edited[rows(j)]+=correction
    def adam(g):
        rate=.01*min(1,age/16384)*max(.01,.01**(age/524288))
        mom=.9*m+.1*g
        var=.999*v+.001*g*g
        delta=(mom/(1-.9**(age+1)))/((var/(1-.999**(age+1))).sqrt()+1e-8)
        new=w.detach()*(1-.001*rate)-rate*delta
        return torch.stack([g,new,mom,var]).numpy()
    return adam(native),adam(edited)


def audit(s,x,age,j):
    errs=[]
    worst=np.zeros(3)
    logs=None
    for k,arm in enumerate(ARMS):
        g=np.empty(P,dtype=np.float32)
        z=s.copy()
        d=advance(z,age,x[None],arm,j,logs,log=True,gradient=g)
        if arm=='U':
            logs=d
        if k<2:
            truth=untied(s,j,x,age)[k]
            errs.append(abs(np.vstack([g,z])-truth).max(1))
        mask=np.zeros(P,bool)
        mask[rows(j)]=True
        delta=z[0].astype(float)-s[0]
        lengths=np.array([np.linalg.norm(delta[b]) for b in (mask,~mask)])
        np.testing.assert_allclose(lengths,d[0,1:3],rtol=1.e-13)
        if arm in 'HRLI':
            worst[:2]=np.maximum(worst[:2],abs(lengths/logs[0,1:3]-1))
        if arm=='G':
            worst[2]=max(worst[2],abs(np.linalg.norm(delta)/np.linalg.norm(logs[0,1:3])-1))
        if arm in 'HRAI':
            assert np.isclose(abs(d[0,0]),abs(logs[0,0]),rtol=1.e-6,atol=1.e-7)
    return np.max(errs,0),worst


def pilot():
    s=prefix(2440001,2440101,AGE)
    x=batches(RNG(2440600),1)[0]
    for j in (int(s[0,:16].argmax()), int(s[0,:16].argmin())):
        err,worst=audit(s,x,AGE,j)
        print('development untied',j,'abs g,w,m,v',err,'post-Adam length rel',worst)
        assert err[0]<1e-5 and err[1]<1e-6 and max(worst)<.0005


if __name__=='__main__':
    torch.set_num_threads(1)
    pilot()
