"""Linearized contrast response from the switch weights and two optimizer histories."""
import sys

import numpy as np
from scipy.special import softmax

from experiments.reversal import cases
from spec import CACHE,PILOT,RATES,TEST,digest,initial

ARMS = 'AMVBmvbZR'
HORIZONS = (1,4,16,64)


def design(seed,n):
    q = cases(9,1,seed,n)
    x = np.concatenate([np.broadcast_to(q.prefix[:,None],(2,2,n,9)),
                        np.broadcast_to(q.suffix[None],(2,2,n,1))],-1)
    coefficient = q.mass.prod(0)/(2*q.mass.sum(0))
    y = np.eye(10)[q.target]
    return x.reshape(-1,10), ((y-y[::-1])*coefficient[None,None,:,None]).reshape(-1,10)


def gradient(w,x,dz=None):
    """One weight gradient per 1024 examples, linear contrast or natural loss gradient."""
    wi,r,o = w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
    h = [np.zeros((len(x),16))]
    for xt in x.T:
        h.append(np.maximum(h[-1]@r.T+xt[:,None]*wi,0))
    if dz is None:
        dz = softmax(h[-1]@o.T,axis=1)
        dz[np.arange(len(x)),x.argsort(1)[:,-2]] -= 1
    do = dz.T@h[-1]
    dh = dz@o
    di,dr = np.zeros_like(wi),np.zeros_like(r)
    for j in reversed(range(10)):
        da = dh*(h[j+1]>0)
        di += x[:,j]@da
        if j:
            dr += da.T@h[j]
            dh = da@r
    return np.r_[di,dr.ravel(),do.ravel()]/len(x)


def fields(w,quartets,iid):
    x,y = quartets
    batches = np.array([gradient(w,b) for b in iid.reshape(-1,1024,10)])
    d = np.mean([gradient(w,a,b) for a,b in zip(x.reshape(-1,4096,10),y.reshape(-1,4096,10),strict=True)],0)*4
    return np.stack([d,batches.mean(0),(batches*batches).mean(0)])


def predict(src,f):
    d,g,g2 = f
    result,delta = {},{}
    for arm in ARMS:
        _,i,j,_ = initial(arm+'C')
        m,v = [src[k] if k is not None else np.zeros_like(d) for k in (i,j)]
        total = np.zeros_like(d)
        steps,rows = [],[]
        for t,lr in enumerate(RATES['C'][:max(HORIZONS)],1):
            m = .9*m+.1*g
            v = .999*v+.001*g2
            step = -float(lr)*(.001*src[0]+m/(np.sqrt(v)+1e-8))
            if arm.islower():
                step *= np.linalg.norm(delta['A'][t-1])/max(1e-20,np.linalg.norm(step))
            steps.append(step)
            total += step
            if t in HORIZONS:
                rows.append(total.copy())
        result[arm],delta[arm] = rows,steps
    dx = np.array(list(result.values()))
    return dx, dx@d


def test():
    import torch as th
    from az.zoo import initialize,flat
    th.set_num_threads(1)
    x,y = design(PILOT,1024)
    net = initialize(PILOT).double()
    for b in (y,None):
        z = net[1](net[0](th.from_numpy(x)[...,None])[1][0])
        if b is None:
            loss = th.nn.functional.cross_entropy(z,th.from_numpy(x.argsort(1)[:,-2]))
        else:
            loss = (z*th.from_numpy(b)).sum()/len(x)
        expected = th.cat([v.flatten() for v in th.autograd.grad(loss,tuple(net.parameters()))]).numpy()
        observed = gradient(flat(net),x,b)
        np.testing.assert_allclose(observed,expected,atol=1e-13,rtol=0)
        print('independent gradient check, linear' if b is not None else 'independent CE gradient',np.max(abs(expected-observed)))
    f = fields(flat(net),design(TEST+10,16384),np.random.default_rng(TEST+11).normal(size=(65536,10)))
    src = np.tile(flat(net),(9,1))
    src[1:5] = f[[1,2,1,2]]
    dx,response = predict(src,f)
    np.testing.assert_array_equal(dx[:4],np.broadcast_to(dx[0],dx[:4].shape))
    print('design smoke zero transplant',dx.shape,response.shape)


def forecast(first,count):
    q = design(TEST+10,16384)
    x = np.random.default_rng(TEST+11).normal(size=(65536,10))
    for seed in range(first,first+count):
        with np.load(CACHE/f'train{seed}.npz') as f:
            src = f['src'].astype(float)
        estimate = fields(src[0],q,x)
        dx,resp = predict(src,estimate)
        print(seed,'only switch state used',digest((estimate,dx,resp)))
        np.savez(CACHE/f'forecast{seed}.npz',fields=estimate,dx=dx,pred=resp)


if __name__=='__main__':
    if sys.argv[1]=='check':
        test()
    else:
        forecast(*map(int,sys.argv[1:3]))
