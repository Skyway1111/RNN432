"""Direct autograd and literal recurrence checks, including parameterized models."""
import sys
import time

import numpy as np
import torch as th

import acquire as ac
import engine as en
import exact
from cube import CACHE, H, L, SIGNS, X, Y, contrast, initial, logits, prefix, sector
from geometry import channel_logits, strict

th.set_num_threads(1)
th.set_default_dtype(th.float64)


def forward(a, r, o, x, late=None):
    h = th.relu(x[..., :1]*a[:, None])
    k = th.relu(x[..., 1:2]*a[:, None]+h@r.mT)
    q = k@(r if late is None else late).mT
    z = th.relu(x[..., 2:]*a[:, None]+q)@o.mT
    return z, q


def full(w, x):
    return forward(w[:, :4],w[:,4:20].reshape(-1,4,4),w[:,20:].reshape(-1,3,4),x)


def reduced(w, x, shift, factors=False):
    if factors:
        b, write, c = w[:, :2],w[:, 2:6],w[:, 6:8]
    else:
        rho = .9*th.sigmoid(w[:, :1])
        b = th.cat([th.ones_like(rho),rho],1)
        B = w[:, 3:5]
        A = w[:, 1:3]-shift[:, None]*B
        long = (B-rho*A)/(1-rho)
        short = (A-B)/(1-rho)
        write = th.cat([long[:, :1],short,long[:, 1:]],1)
        c = w[:, 5:7]
    a = th.broadcast_to(th.tensor([1.,1.,-1.,-1.]),(len(w),4))
    b = th.cat([b,b.flip(1)],1)
    c = th.cat([c,-c.flip(1)],1)
    return forward(a,b[:, :, None]*write[:,None],th.stack([c,0*c,-c],1),x)


def rank(w,x,first=None,late=None):
    a,b,write = w[:, :4],w[:,4:8],w[:,8:12]
    o = w[:,12:24].reshape(-1,3,4)
    r = b[:, :, None]*write[:,None]
    if first is None:
        return forward(a,r,o,x)
    return forward(a,r+w[:,24,None,None]*first,o,x,r+w[:,24,None,None]*late)


def symmetry(g):
    a,b,w = g[:, :4],g[:,4:8],g[:,8:12]
    o = g[:,12:24].reshape(-1,3,4)
    return th.cat([.5*(a-a.flip(1)),.5*(b+b.flip(1)),.5*(w+w.flip(1)),
                   .5*(o+o.flip((1,2))).flatten(1),g[:,24:]],1)


def ce(z,y):
    if y.ndim==1:
        y = y.repeat(len(z))
    return th.nn.functional.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum')/z.shape[1]


def check():
    rng = np.random.default_rng([1998001, 50])
    n = 128
    seeds = np.arange(1998000,1998000+n)
    w=initial(seeds)
    x=th.tensor(X/9)
    labels=th.tensor(Y)
    errors = {}
    def compare(name,a,b):
        d = abs(a-b.detach().numpy()).max()
        errors[name] = max(errors.get(name,0.),d)
        assert d < 5e-12, (name,d)
    p=th.tensor(w,requires_grad=True)
    z,q=full(p,x)
    compare('drive',prefix(w)[2][:, :, None].repeat(4,2).reshape(n,16,4),q)
    compare('logits',logits(w),z)
    compare('contrast',contrast(w),th.autograd.grad(ce(z,labels[1])-ce(z,labels[0]),p,retain_graph=True)[0])
    b, band, ext, _ = sector(w)
    mix = .5*(ce(z,labels[0])+ce(z,labels[1]))
    compare('mixture',en.grad(w,0)[0],th.autograd.grad(-mix,p,retain_graph=True)[0])
    np.testing.assert_allclose(en.grad(w,4)[0]+en.grad(w,5)[0],en.grad(w,0)[0],atol=1e-14)
    np.testing.assert_array_equal(contrast(w)[b],0.)
    for i,t in enumerate([1,-1,2]):
        raw,code = en.grad(w,t)
        compare('ordinary',raw,th.autograd.grad(-ce(z,labels[i]),p,retain_graph=True)[0])
        np.testing.assert_array_equal(b, ~code.any(1))
        np.testing.assert_array_equal(band.transpose(0, 2, 1).reshape(-1,16), (code[:, :1] >> np.arange(16)) & 1)
        np.testing.assert_array_equal(ext!=0,(code[:,1:] >> np.arange(4)) & 1)
        for dim in [7,8,24]:
            u = rng.normal(size=(n,dim))
            v = np.zeros((n,3,dim))
            v[:,0]=u
            a=th.tensor(u,requires_grad=True)
            shift=rng.uniform(-.5,.5,n)
            if dim==24:
                pred=rank(a,x)[0]
            else:
                pred=reduced(a,x,th.tensor(shift),dim==8)[0]
            got=en.centered(v,shift,1,t) if dim==7 else en.factors(v,1,t)
            compare('parameters'+str(dim),got,th.autograd.grad(-ce(pred,labels[i]),a)[0])
        sample = rng.normal(size=(1,3,1024))
        data = th.tensor(sample[0].T)
        y = data.sort(1).indices[:,1] if t==2 else data.abs().sort(1).indices[th.arange(1024), (data.prod(1)*t>0).long()]
        pred=full(p[:1],data)[0]
        got=en.gaussian(en.state(w[:1])[0][0],sample,t)
        compare('Gaussian',got,th.autograd.grad(-ce(pred,y),p)[0][0])
    u = w[b]
    key = rng.integers(16,size=len(u))
    f = th.tensor(u,requires_grad=True)
    i,j = key//4,key%4
    ix = np.arange(len(u))
    q = full(f,x)[1][ix,j*4,i].abs()
    a = f[ix,i].abs()
    toward = th.minimum(q-L*a,H*a-q).sum()
    compare('normal',en.normal(u,key),th.autograd.grad(toward,f)[0])
    for variant in (False,True):
        u,m,r,grid,d = ac.task(seeds,variant)
        data = th.tensor(np.column_stack((grid[:,0],np.ones(n),grid[:,1])))[:,None].repeat(1,16,1)
        data[:,[0,3,4,7,8,11,12,15],2]=th.tensor(grid[:,2,None]).expand(-1,8)
        data *= th.tensor(np.sign(X))[None]
        for k, (left,right) in enumerate([('p','p'),('p','m'),('g','0'),('m','m')]):
            v = np.zeros((n,3,25))
            v[:,0]=u
            if k: v[:,0,24]=rng.normal(size=n)
            p=th.tensor(v[:,0],requires_grad=True)
            z=rank(p,data,th.tensor(d[left]),th.tensor(d[right]))[0]
            if not variant:
                compare('split',channel_logits(v[:,0],d[left],d[right]),z)
            got=en.channel(v,d[left],1,late=d[right],grid=grid)
            compare('channel',got,symmetry(th.autograd.grad(-ce(z,labels[0]),p)[0]))
    print('Independent Torch max abs errors',errors)
    from experiments.sign_memory import networks
    a,r,o=networks()[1]
    w0=np.r_[a,r.ravel(),o.ravel()]
    results = []
    for t in (1,-1,2):
        for j in (0,1):
            l,h,witness = exact.search(w0,t,j,full=True)
            rev = exact.search(w0,t,j,True,True)
            assert (l,h,bool(witness))==(rev[0],rev[1],bool(rev[2]))
            assert bool(witness)==(t==1 and j==0)
            if witness:
                results.append((str(witness),str(exact.certify(w0,t,j,witness))))
    print('Independent integer reference witness and Fraction minimum',results)


if __name__=='__main__':
    check()
