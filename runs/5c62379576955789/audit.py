"""Separate posterior sums, Torch forward, direct coefficient expansion and exact replay."""
from itertools import combinations, product
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
import torch

from az import zoo
from az.field import pack
from az.model import W
from az.orders import project
import choice
import cubes
from train import train_split, split_update
from triples import (COUNT,DEN,FIT,Results,answer,center,digest,file,groups,
                     normal,score,stamp,weights)


def posterior(x,slots):
    n = 10-len(slots)
    if n==10:
        return np.full_like(x,.1)
    order = np.array(slots)[x[:,slots].argsort(1)]
    r = np.arange(len(x))
    k = order[:,-1]
    m = x[r,k]
    top = n*(1-m)*m**(n-1)
    if len(slots)>1:
        second = x[r,order[:,-2]]**n
    else:
        second = 0.
    p = np.broadcast_to(((1-top-second)/n)[:,None],x.shape).copy()
    p[:,slots] = 0
    p[r,k] = top
    if len(slots)>1:
        p[r,order[:,-2]] = second
    return p


def grouped(x):
    u=ndtr(x)
    out = np.zeros((len(x),2,10))
    for j in range(2):
        for i,k in combinations(range(8),2):
            s = (i,k,8+j)
            for m in range(4):
                for z in combinations(s,m):
                    out[:,j]+=(-1)**(3-m)*posterior(u,z)
    return out


def torch_net(w):
    net = zoo.initialize(1937600).double()
    torch.nn.utils.vector_to_parameters(torch.from_numpy(pack(w)),net.parameters())
    return net


def forward(net,x):
    with torch.no_grad():
        h,_ = net[0](torch.from_numpy(x[...,None]))
        return net[1](h[:,-1]).numpy()


def compare(label,p,q,tol=1e-10):
    err = np.max(abs(p-q))
    print('check',label,err)
    assert err<tol


def verify_gradients(w,x,t):
    # Differentiate the absolute value term directly.
    net = torch_net(w)
    a,r,o = net.parameters()
    d = torch.zeros(len(x),16,dtype=torch.float64)
    for v in torch.from_numpy(x).T:
        s = d@r.T + v[:,None]*a.T
        d = s.relu()
    y = torch.eye(10,dtype=torch.float64)[answer(x)]
    target = torch.from_numpy(t)
    loss = torch.nn.functional.cross_entropy(d@o.T,y)
    for tag in ('L9','V9','L10'):
        q = target[:,int(tag[1:])-9]
        term = s.abs() if tag.startswith('V') else s
        f = loss+.5*(q*(term@o.T)).sum()/len(x)
        grad = torch.autograd.grad(f,net.parameters(),retain_graph=True)
        state = zoo.training(torch_net(w))
        split_update(state,torch.from_numpy(x),y,target,tag)
        for k,(v,b) in enumerate(zip(state[0].parameters(),grad)):
            compare(f'gradient.{tag}.{k}',v.grad.numpy(),b.numpy())


def expanded(x):
    a,b = x.clip(0).T,(-x).clip(0).T
    pairs = list(combinations(range(10),2))
    f = [*a,*b]
    for u,v in ((a,a),(b,b),(a,b),(b,a)):
        f.extend(np.minimum(u[i],v[j]) for i,j in pairs)
    for reverse in (False,True):
        for i,j in pairs:
            if reverse:
                i,j=j,i
            z = 5*(a[j]-.9*a[i])
            f.append(np.clip(z,0,a[i]))
    for reverse in (False,True):
        for i,j in pairs:
            if reverse:
                i,j=j,i
            f.append(np.minimum(a[i],.5*a[j]))
    return np.stack(f,1)


def local(x,c):
    h = np.zeros_like(x)
    for k,(i,j) in enumerate(combinations(range(10),2)):
        low = np.minimum(x[:,i],x[:,j])
        gap = x[:,i]-x[:,j]
        cap = np.maximum(low-2*abs(gap),0)
        s=0.
        for v,r in zip(c[k],(-.25,-.12,-.065,-.025,0,.04,.085,.18)):
            s += v*np.clip(10*(gap-low*r),0,cap)
        h[:,i]+=s
        h[:,j]-=s
    return h


def correction(x):
    m,c = [quad(lambda v:min(v,z)*np.exp(-v*v/2)/np.sqrt(2*np.pi),0,12,points=[.8])[0]
           for z in (12,.8)]
    a = np.maximum(x,0).T
    vals=[]
    for u,v in ((a-m,a.clip(max=.8)-c),(a.clip(max=.8)-c,a-m)):
        for i in range(10):
            for j in range(10):
                if i!=j:
                    vals.append(sum(u[i]*v[j]*v[k] for k in range(10) if k!=i and k!=j))
    return np.stack(vals,1)


def gate_check(w,seed):
    x,ij,alt = cubes.sample(seed,512)
    rng = np.random.default_rng(seed+1)
    perm = rng.permutation(16)
    scale = np.exp(rng.standard_normal(16))
    a,r,o=w
    w2 = W(a[perm]*scale,r[np.ix_(perm,perm)]*scale[:,None]/scale,o[:,perm]/scale)
    net = torch_net(w)
    for t in (8,9):
        grid = cubes.panel(x,ij,alt,t)
        y = forward(net,grid.reshape(-1,10)).reshape(8,len(x),10)
        h,d,g,l = cubes.route(w,x,ij,alt,t)
        compare('torch route',y,h@o.T)
        chi = (cubes.PARITY[:,None,None])
        compare('third',np.sum(chi*y,axis=0),d@o.T)
        edit = h-chi*(d-l)/8
        compare('edit',cubes.diff(edit),l)
        for j in range(3):
            on = cubes.BITS[:,j]==1
            compare(f'preserves pair {j}',edit[on]+edit[~on],h[on]+h[~on])
        h2,d2,g2,l2=cubes.route(w2,x,ij,alt,t)
        compare('gauge',g@o.T,g2@w2[2].T)
        compare('gauge edit',(d-l)@o.T,(d2-l2)@w2[2].T)
        sel = cubes.choose(w,(x,ij,alt),t)
        sel2 = cubes.choose(w2,(x,ij,alt),t)
        for k in sel:
            np.testing.assert_array_equal(sel[k],perm[sel2[k]])


def preflight():
    x = normal(1937601,2048)
    t = groups(x,True)
    compare('posterior',t[:,:2],grouped(x))
    compare('all triples',t[:,2],project(x,3)[0][:,-1])
    compare('expand T',choice.raw(x,'T'),correction(x))
    v = np.random.default_rng(1937602).standard_normal(4160)
    compare('expand P',choice.scores(x,'Wide',0,v),
            expanded(x)@v[:3800].reshape(-1,10)+local(x,v[3800:].reshape(45,8)))
    for m in (3,4):
        bits = np.array(list(product(range(2),repeat=m)))
        sign = np.prod(2*bits-1,1)
        z = np.stack([np.where(b[np.arange(10)%m],x[:64],x[64:128]) for b in bits]).reshape(-1,10)
        for name,h in [('P',choice.scores(z,'Wide',0,v)),('W',choice.raw(z,'W')),('T',choice.raw(z,'T'))]:
            r = h.reshape(len(sign),64,-1)
            error = np.max(abs(np.einsum('b,bij->ij',sign,r)))
            print('mixed',m,name,error)
            if m==4 or name!='T':
                assert error<1e-11
            else:
                assert error>.1
    w = zoo.checkpoint(0,2**22)
    verify_gradients(w,x[:256],t[:256,:2])
    gate_check(w,1937603)
    cubes.check()
    if 'held' not in sys.argv:
        smoke = train_split(1937100,1937200,1040)
        print('smoke',len(smoke))
        assert len(smoke)==8


def replay():
    rows = train_split(1920000,1921000,8192)
    with np.load(file(0)) as src:
        assert set(rows)==set(src)
        for key in rows:
            np.testing.assert_array_equal(rows[key],src[key])
    print('full replay exact',len(rows))


def independent_lessons():
    x = normal(1928000,65536)
    t = np.vstack([grouped(a) for a in np.array_split(x,8)])
    compare('held supervision',t,groups(x))
    def stats(w):
        net = torch_net(w)
        z = np.vstack([forward(net,v) for v in np.array_split(x,4)])
        q = np.eye(10)[z.argmax(1)]
        scale = np.sqrt(np.sum(center(z)**2)/len(x))
        s = np.array([np.sum(t*a[:,None,:],axis=(0,2))/len(x)/DEN[:2] for a in (z,q)])
        return np.r_[s[0]/scale,s[1],s[0]]
    data=[]
    for i in range(COUNT):
        a,b,c,d,e,f = [stats(weights(i,k)) for k in ('N1024','N4096','D94096','D104096','L94096','V94096')]
        v = np.r_[(b[:2]-a[:2]).mean(), ((d-c)[::2]-(d-c)[1::2])/2,
                  e[0]-f[0],b[4]-c[4],b[4]-f[4]]
        stamp(f'independent lesson {i}',v)
        data.append(v)
    out=Results(COUNT)
    for k,v in zip(('rise','zDID','choiceDID','rawDID','L9-V9','rawN-D9','rawN-V9'),np.array(data).T):
        out.report('audit.'+k,v)


def independent_choices():
    x = normal(1928001,65536)
    b = expanded(x)
    t = correction(x)
    a = answer(x)
    rows=[]
    for i in range(FIT):
        row=[]
        for age in (1024,4096):
            w = weights(i,'N'+str(age))
            y = forward(torch_net(w),x).argmax(1)
            with np.load(choice.path(i,age,'')) as fc:
                p = b@fc['P'][:3800].reshape(-1,10)+local(x,fc['P'][3800:].reshape(45,8))
                s = p+t@fc['T']
            r,q = p.argmax(1),s.argmax(1)
            diff = (q==y).astype(float)-(r==y)
            row.extend([diff.mean(),diff[y!=a].mean(),(diff*((r!=a)&(q!=a))).mean()])
            stamp(f'independent choice {i} {age} {digest(y,r,q)}',row[-3:])
        rows.append(row)
    for k,v in zip(('1024A','1024R','1024WW','4096A','4096R','4096WW'),np.array(rows).T):
        Results(FIT).report('audit.'+k,v)


if __name__=='__main__':
    preflight()
    if 'held' in sys.argv:
        replay()
        independent_lessons()
        independent_choices()
        gate_check(weights(0,'N4096'),1928002)
