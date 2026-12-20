"""Exploratory transfer of the 12-order solver to the three-input median."""
import itertools
import sys
from time import process_time

import numpy as np
import torch
from torch.nn import functional as fn

from az.median import integrate
from az.zoo import initialize, flat
from common import ROOT, ORDERS
from design import LATIN, digest

torch.set_num_threads(1)
K,L,H,CHECK = 6,512,6144,128
ORD=ORDERS[LATIN]
GROUPS=np.array(list(itertools.permutations(range(3))))
U=np.ones(3)/np.sqrt(3)
V=np.array([1.,-1.,0.])/np.sqrt(2)
W=np.array([1.,1.,-2.])/np.sqrt(6)


def vectors(offset, phi, radius):
    phase=np.cos(phi)[...,None]*V + np.sin(phi)[...,None]*W
    x=radius[...,None]*(offset[...,None]*U + np.sqrt(1-offset**2)[...,None]*phase)
    return x[...,GROUPS].reshape(*x.shape[:-2],-1,3)


def representatives():
    z=(np.arange(4)+.5)/4
    jitter,phase=map(np.ravel,np.meshgrid(z,z))
    bins=np.arange(K+1)[:,None]
    offset=-1+2*np.where(bins==K,jitter,(bins+jitter)/K)
    return vectors(offset,(phase-.5)*np.pi/3,np.full_like(offset,2*np.sqrt(2/np.pi)))


def batches(seed):
    rng=np.random.default_rng([seed,7])
    r=np.sqrt(rng.chisquare(3,(L,4)))
    phase=2*np.pi*rng.random(r.shape)
    jitter=rng.random(r.shape)
    offset=-1+2*(np.arange(K)[:,None,None]+jitter)/K
    head=vectors(offset,phase,r)
    tail=np.random.default_rng([seed,8]).standard_normal((H-K*L,24,3))
    return np.concatenate((head.reshape(-1,24,3),tail))


def logits(w,x):
    a=w[:,None,:4]
    r=w[:,4:20].reshape(-1,4,4).transpose(1,2)
    o=w[:,20:].reshape(-1,3,4).transpose(1,2)
    h=fn.relu(x[:,:,:1]*a)
    for j in (1,2):
        h=fn.relu(x[:,:,j:j+1]*a + h @ r)
    return h @ o


def train(seeds,forecast,limit=H):
    n=len(ORD)
    w0=np.array([flat(initialize(int(seed),(4,3))) for seed in seeds])
    w=torch.nn.Parameter(torch.from_numpy(np.repeat(w0,n,axis=0)))
    stride=32 if forecast else 1
    source=([representatives()]*len(seeds) if forecast else [batches(seed) for seed in seeds])
    samples=torch.from_numpy(np.stack(source))
    group=np.repeat(np.arange(len(seeds)),n)
    routes=np.tile(ORD,(len(seeds),1))
    idx=torch.arange(len(group))
    t=np.arange(limit)
    lr=.02*np.minimum(1,t/16384)*np.maximum(.01,.01**(2*t/2**20))
    summed=lr.reshape(-1,stride).sum(1).tolist()
    opt=torch.optim.AdamW([w],lr=0,weight_decay=.001,betas=(.9**stride,.999**stride))
    paths=[w.detach().numpy().copy()]
    for t in range(0,limit,stride):
        block,sub=divmod(t,L)
        if forecast:
            ix=routes[:,block] if block<K else np.full(len(routes),K)
        else:
            ix=routes[:,block]*L+sub if block<K else np.full(len(routes),t)
        x=samples[group,ix]
        pred=logits(w,x)
        y=x.argsort(2)[:,:,1]
        loss=fn.cross_entropy(pred.flatten(0,1),y.flatten(),reduction='sum')/x.shape[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]['lr']=summed[t//stride]
        opt.step()
        if (t+stride)%CHECK==0:
            paths.append(w.detach().numpy().copy())
    path=np.stack(paths,axis=1).reshape(len(seeds),n,-1,32)
    return path


def initial_ce(seeds):
    w=torch.from_numpy(np.array([flat(initialize(int(s),(4,3))) for s in seeds]))
    x=torch.from_numpy(representatives()[:-1].reshape(1,-1,3)).expand(len(seeds),-1,3)
    loss=fn.cross_entropy(logits(w,x).reshape(-1,3),x.argsort(2)[:,:,1].flatten(),reduction='none')
    return loss.reshape(len(seeds),K,-1).mean(2).numpy()


def estimate(seeds,forecast,limit=H):
    tic=process_time()
    path=train(seeds,forecast,limit)
    trained=process_time()
    score=integrate(path).accuracy[...,0].copy()
    clock=[trained-tic,process_time()-trained]
    print('median',seeds[0],len(seeds),'forecast',forecast,'CPU train,score',*np.round(clock,4),flush=True)
    return score,clock,path


def smoke():
    seed=5590024
    x=batches(seed)
    head=x[:K*L].reshape(K,L,24,3)
    assert np.all(head.argsort(-1)[...,1]==head[0].argsort(-1)[...,1])
    norms=np.linalg.norm(head,axis=-1)
    np.testing.assert_allclose(norms/norms[0],1,rtol=1.e-13)
    score,_,path=estimate([seed],False,256)
    from az.zoo import training,update
    state=training(initialize(seed,(4,3)).double())
    for z in x[L*ORD[0,0]:L*ORD[0,0]+256]:
        a=torch.from_numpy(z)
        update(state,a,a.argsort(1)[:,1])
    err=abs(flat(state[0])-path[0,0,-1]).max()
    assert err<1e-10
    z=torch.from_numpy(np.random.default_rng([seed,9]).standard_normal((1,65536,3)))
    pred=logits(torch.from_numpy(path[0,0,-1:]),z)
    empirical=(pred.argmax(2)==z.argsort(2)[:,:,1]).double().mean().item()
    print('matched orders, stock 256 parameter error',err,'analytic',score[0,0,-1],
          'independent 65536',empirical)
    assert abs(score[0,0,-1]-empirical)<.01


def collect(first,n,forecast):
    seeds=np.arange(first,first+n)
    rows=[]
    for lo in range(0,n,8):
        scores,cost,path=estimate(seeds[lo:lo+8],forecast)
        rows.append((scores,cost))
    actual=np.concatenate([z[0] for z in rows])
    tag='plan' if forecast else 'truth'
    print(tag,actual.shape,digest(actual))
    np.savez_compressed(ROOT/'tmp'/f'median{first}-{tag}.npz',acc=actual,ce=initial_ce(seeds),
                        cpu=np.array([z[1] for z in rows]))


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        smoke()
    else:
        collect(int(sys.argv[2]),int(sys.argv[3]),sys.argv[1]=='plan')
