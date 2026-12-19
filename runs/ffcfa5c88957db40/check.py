"""Independent Torch training, analytic identities and replay."""
from copy import deepcopy
import sys

import numpy as np
import torch
from az import field,median,response,zoo
from design import folded_covariance
from engine import batched,evolve,draw,pairs,flux
from experiment import ARMS,PAIRS,stream,table,N,H,EYE
from law import forecast,stats,adjoint,advance
from observe import observe
from run import SPLITS,block,rows,digest

torch.set_num_threads(1)


def replay(state,x,sign):
    """Stock Torch backprop and optimizer, one mask per update at each branch's own W."""
    net,opt,scheduler=state
    parameters=tuple(net.parameters())
    gradients=[]
    for data in x:
        v=torch.from_numpy(data.T)
        labels=v.sort(dim=1,stable=True).indices[:,1]
        logits=net[1](net[0](v[...,None])[1][0])
        grad=torch.autograd.grad(torch.nn.functional.cross_entropy(logits,labels),parameters)
        gradients.append(torch.cat([g.flatten() for g in grad]))
    g=gradients[0]
    if len(gradients)==2:
        a,b=gradients
        code=torch.from_numpy(sign)
        g=torch.where(code==1,a,torch.where(code==-1,b,torch.where(code==2,torch.maximum(a,b),
                                                               torch.minimum(a,b))))
    for p,tensor in zip(parameters,torch.split(g,[4,16,12])):
        p.grad=tensor.reshape_as(p)
    opt.step()
    scheduler.step()


def train(p,o,t,i,dev):
    seed=(2230000 if dev else 2220000)+i
    base=zoo.training(zoo.initialize(seed,(4,3)).double())
    rng=stream(2222000,i,t,dev=dev)
    for k in range(t):
        x=torch.from_numpy(draw(rng,1)[0,0].T)
        zoo.update(base,x,x.sort(dim=1,stable=True).indices[:,1])
    err=abs(zoo.snapshot(base)-p['state']).max()
    print('Torch prefix',i,t,'max |W,m,v error|',err)
    assert err<1.e-7
    # Reset to the exact common FP64 state to keep prefix roundoff separate.
    net,opt,_=base
    with torch.no_grad():
        offset=0
        for param in net.parameters():
            for x,y in zip((param,opt.state[param]['exp_avg'],opt.state[param]['exp_avg_sq']),p['state']):
                x.copy_(torch.from_numpy(y[offset:offset+param.numel()]).reshape_as(x))
            offset+=param.numel()
    first=draw(stream(2226000,i,t,0,0,dev),N,2)
    tail=draw(stream(2226000,i,t,0,1,dev),H)
    rms=[]
    for k in (0,1,6,8,11):
        for r,d in enumerate([-1,1]):
            q=deepcopy(base)
            for x,sign in zip(first,d*p['coins'][0,:,None]*p['rules'][k]):
                replay(q,x,sign)
            for x in tail:
                replay(q,x,None)
            rms.append(abs(zoo.snapshot(q)-o['allstates'][r,k]).max())
    print('Torch +160 arms N A C X G both orientations max error',max(rms))
    assert max(rms)<1.e-7


def verify_geom(p,o,rng,pair):
    w=o['weights'][0,:,1]
    q=pairs(*w)
    reverse=pairs(*w[::-1])
    np.testing.assert_allclose(q,reverse.swapaxes(-1,-2),atol=2e-13)
    np.testing.assert_allclose(table(q,pair),o['paired'][0,1],atol=1e-13)
    acc=np.array([np.einsum('tyyb->',q),np.einsum('tyay->',q)])
    err=abs(acc-median.integrate(w).accuracy[:,0]).max()
    scale=np.exp(rng.uniform(-1.,1.,4))
    idx=rng.permutation(4)
    def transform(u):
        a,r,b=field.unpack(u,4,3)
        return field.pack(((a*scale)[idx],(r*scale[:,None]/scale)[idx][:,idx],(b/scale)[:,idx]))
    alt=pairs(*map(transform,w))
    np.testing.assert_allclose(q.sum(0),alt.sum(0),atol=2e-12)
    v=p['state'][0]
    z=rng.normal(size=32)
    pred=flux(v)@z
    gauge=flux(transform(v))@transform(z)
    np.testing.assert_allclose(pred,gauge,rtol=1.e-7,atol=1.e-9)
    ep=1.e-8
    t=pairs(v-z*ep,v+z*ep).sum((0,1))
    a,b=np.triu_indices(3,1)
    rate=(t[b,a]-t[a,b])/(2*ep)
    # Independent rowwise reference against the full 27-cell table.
    hist=np.zeros((3,3,3))
    for _ in range(16):
        x=rng.normal(size=(16384,3))
        y=x.argsort(1)[:,1]
        ans=[]
        for m in w:
            f=field.unpack(m,4,3)
            ans.append((field.states(f,x)[0][-1]@f.Wo.T).argmax(1))
        np.add.at(hist,(y,*ans),1)
    exact=q.sum(0)
    residual=abs(hist/2**18-exact)/np.sqrt(exact*(1-exact)/2**18+2**-36)
    print('median max error',err,'signed finite diff max',abs(pred-rate).max(),
          '27 cells max standardized error',residual.max())
    assert err<1.e-11 and residual.max()<7
    np.testing.assert_allclose(pred,rate,atol=1.e-6,rtol=1.e-5)


def verify_grad(state,rng,t):
    w=state[0]
    x=draw(rng,4)
    s=stats(w,x[:,0].transpose(0,2,1).reshape(-1,3))
    z=x[:,0].transpose(0,2,1).reshape(-1,3)
    model=field.unpack(w,4,3)
    prob,j=response.jacobian(model,z)
    row=np.einsum('nij,ni->nj',j,prob-np.eye(3)[z.argsort(1)[:,1]])
    np.testing.assert_allclose(s.cov,np.cov(row.T,bias=True),atol=1e-12)
    np.testing.assert_allclose(s.gn,response.curvature(model,z)[0],atol=1e-12)
    np.testing.assert_allclose(batched(w,x)[:,0],row.reshape(4,1024,32).mean(1),atol=1e-13)
    L=forecast(state,t,32,lambda w,k:s,block=32)
    v=rng.normal(size=(32,32))
    result=advance(L,v)
    dual=np.einsum('kij,kj->i',adjoint(L,EYE),v)
    np.testing.assert_allclose(dual,result,rtol=1.e-9,atol=1.e-11)
    # Check folded cross-moments directly on iid batch differences.
    g=np.concatenate([batched(w,draw(rng,128,2)) for _ in range(32)])
    d=g[:,0]-g[:,1]
    empirical=abs(d).T@abs(d)/len(d)
    ref=np.mean([stats(w,rng.normal(size=(4096,3)),0).cov for _ in range(32)],0)/1024
    predicted=folded_covariance(ref)
    print('adjoint max error',abs(result-dual).max(),'batch covariance relative norm error',
          np.linalg.norm(d.T@d/(2*len(d))-ref)/np.linalg.norm(ref),
          'folded relative norm error',np.linalg.norm(empirical-predicted)/np.linalg.norm(predicted))


def audit(name,n):
    t,i,_=SPLITS[name]
    dev=name=='dev'
    for p,o in list(zip(rows(block(name,'forecast',i)),rows(block(name,'observe',i))))[:n]:
        i=int(p['idx'])
        rng=stream(2228000,i,t,dev=dev)
        print('Replay',name,i)
        copy=dict(idx=i,**observe(p,i,t,dev))
        assert digest(copy)==digest(o)
        print('Replayed complete outcome',digest(copy))
        verify_geom(p,o,rng,i%3)
        verify_grad(p['state'],rng,t)
        train(p,o,t,i,dev)


if __name__=='__main__':
    audit(sys.argv[1],int(sys.argv[2]))
