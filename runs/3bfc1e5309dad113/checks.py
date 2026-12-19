"""Independent untied use, native optimizer, analytic force and response checks."""
import sys

import numpy as np
from scipy.special import ndtr
import torch as th
from torch.nn.functional import cross_entropy, linear
from az.zoo import checkpoint, flat, initialize, training, update
from spec import ARMS, BATCH, MASKS, PATHS, R, T0
from train import capture, grads, pair, resume, sample


def reference(net,x):
    xx = x.numpy()
    y = np.eye(10)[xx.argsort(1)[:,-2]]
    s,m = np.sort(xx[:,:9],axis=1)[:,-2:].T
    a = xx[:,:9]==m[:,None]
    b = xx[:,:9]==s[:,None]
    p = ndtr(-m)/(ndtr(-m)+ndtr(s))
    t = y.copy()
    ok = (xx[:,-1]>m)|(xx[:,-1]<s)
    t[ok,:9] = (a*p[:,None]+b*(1-p[:,None]))[ok]
    t[ok,9] = 0
    yt,tt = pair(x)
    np.testing.assert_array_equal(np.eye(10)[yt.numpy()],y)
    np.testing.assert_allclose(tt.numpy(),t,atol=1e-14)
    wi,r,o = net.parameters()
    last = [p.detach().clone().requires_grad_() for p in [wi,r]]
    h = x.new_zeros(len(x),16)
    for k in range(10):
        a,b = last if k==9 else (wi,r)
        h = (linear(h,b)+linear(x[:,k:k+1],a)).relu()
    z = linear(h,o)
    result = []
    for target in (t,y):
        loss = cross_entropy(z,th.tensor(target))
        result.append(th.autograd.grad(loss,(wi,r,*last,o),retain_graph=True))
    return result


def native():
    assert th.get_num_threads()==th.get_num_interop_threads()==1
    rng = sample(972980,1)
    net = initialize(0)
    np.testing.assert_array_equal(flat(net),np.concatenate([p.ravel() for p in checkpoint(0,0)]))
    net.double()
    x = th.randn(4096,10,dtype=th.double,generator=rng)
    ref = reference(net,x)
    masks = th.zeros(len(MASKS),256,dtype=th.bool)
    for k in range(len(masks)):
        masks[k,th.randperm(256,generator=rng)[:16]]=True
    masks[-2:] = masks[:2]
    masks = masks.reshape(-1,16,16)
    scale = .1+th.rand(16,16,dtype=th.double,generator=rng)
    maxerr=0.
    for k,name in enumerate(ARMS[:-2]):
        grads(net,x,k,masks,scale)
        i = k if k<8 else 7
        a,b,*_ = ref[i>>2]
        c,d = ref[(i>>1)&1][2:4]
        e = ref[i&1][4]
        u = b+d
        if k>=8:
            change = ref[0][1]+ref[0][3]-u
            length = th.linalg.vector_norm(change*masks*scale,dim=(1,2))
            alpha = length[:2].min()/length[k-8] if name.endswith('Dose') else 1
            u = u+change*masks[k-8]*alpha
        for p,v in zip(net.parameters(),(a+c,u,e)):
            maxerr = max(maxerr,(p.grad-v).abs().max().item())
    assert maxerr < 1e-12,maxerr
    print('CPU',th.__version__,'native init exact s0, target 4096, 16 untied vs mixed gradients max',maxerr)
    state = training(initialize(972980))
    for i in range(64):
        x = th.randn(BATCH,10,generator=rng)
        if i==32:
            state2=resume(972980,capture(state),32)
        if i>=32:
            grads(state2[0],x,7)
            state2[1].step()
            state2[2].step()
        update(state,x,x.argsort(-1)[:,-2])
        if i>=32:
            np.testing.assert_array_equal(capture(state),capture(state2))
    print('Every weight, first and second moment, LR exact native N vs 32+32 resume, CPU threads',
          th.get_num_threads(),'interop',th.get_num_interop_threads())


if __name__=='__main__' and sys.argv[1]=='native':
    native()

def analytic():
    from scipy.integrate import quad_vec
    from scipy.optimize._numdiff import approx_derivative
    from az.model import W
    from az.field import unpack
    from force import integrate,label,jacobian,geometry,inputs,states,density
    rng=np.random.default_rng(972800)
    m,s = np.array([[1.],[.1],[-.3]]),np.array([[.5],[-.1],[-.6]])
    a = np.array([-.7,-.001,0.,.8,.002])
    r = rng.normal(size=(3,5))
    r[:,2] = [-1,0,1]
    g,t = integrate(a,r,m,s)
    err=0
    for i,j in np.ndindex(*g.shape):
        h,l = ndtr(-m[i,0]),ndtr(s[i,0])
        pts = [-r[i,j]/a[j]] if a[j]!=0 else None
        def part(lo,hi):
            return quad_vec(lambda v: np.array([1.,v])*density(v)*(r[i,j]+v*a[j]>0),
                            lo,hi,points=pts,epsabs=2e-14)[0]
        v=(l*part(m[i,0],np.inf)-h*part(-np.inf,s[i,0]))/(h+l)
        err=max(err,np.max(np.abs(v-[g[i,j],t[i,j]])))
    print('Normalized Gaussian gate and token integrals, incl zero input, quadrature max',err)
    assert err<1e-12
    x=rng.normal(size=(96,9))
    w=checkpoint(1,2**24)
    d,f=label(w,x)
    u,r,o=map(lambda a:th.tensor(a,requires_grad=True),w)
    i,j=[v.detach().clone().requires_grad_() for v in (u,r)]
    xx=th.tensor(x)
    _,a,b,m,s=inputs(x)
    h=th.zeros(len(x),16,dtype=th.double)
    for v in xx.T:
        h=(linear(h,r)+v[:,None]*u).relu()
    z=linear(h,j)
    # Alternate integration: find active interval per receiver before differentiating the ReLU integral.
    t=-z/i
    high,low=map(th.tensor,(m,s))
    def mass(l,u):
        return (th.special.ndtr(u)-th.special.ndtr(l))*z + i*(th.exp(-l*l/2)-th.exp(-u*u/2))/np.sqrt(2*np.pi)
    def branch(l,u):
        stop=t.clamp(min=l,max=u)
        return th.where(i>0,mass(stop,u),mass(l,stop))
    h1,l1=th.special.ndtr(-high),th.special.ndtr(low)
    inf=th.full_like(high,th.inf)
    value=(l1*branch(high,inf)-h1*branch(-inf,low))/(h1+l1)
    out=(value*(o[a]-o[b])).sum()/len(x)
    response=th.autograd.grad(out,(u,r,i,j,o))
    ref=th.cat([p.flatten() for p in response]).numpy()
    approx=np.r_[f[0,:272],f[1,:272],f[2,272:]]
    err=max(np.max(np.abs(approx-ref)),abs(out.item()-d))
    assert err<2e-12,err
    print('Independent truncated ReLU autograd, untied B,L,O max',err)
    # Compare exact zero-R form on finite complete ordered-position orbits.
    w0 = W(w.Wi,np.zeros_like(w.Wh),w.Wo)
    pairs=np.array([[1.4,.6],[1.4,-.7],[-.1,-.9],[.2,.1]])
    m,s=pairs.T
    h1,l1=ndtr(-m),ndtr(s)
    g=np.where(m<0,.5/h1,np.where(s>0,.5/l1,1.))
    q=h1*l1/(h1+l1)
    sender=((np.maximum(m[:,None]*w.Wi,0)-np.maximum(s[:,None]*w.Wi,0))*(q*g)[:,None]).mean(0)/9
    receiver=np.sign(w.Wi)*(w.Wo[8]-w.Wo[:8].mean(0))
    x=np.full((len(m),9,9,9),-2.)
    for i,j in zip(*np.where(~np.eye(9,dtype=bool))):
        x[:,i,j,i],x[:,i,j,j]=m,s
    d,f=label(w0,x[:,~np.eye(9,dtype=bool)].reshape(-1,9))
    err = np.max(np.abs(f.sum(0)-np.r_[np.zeros(16),np.outer(receiver,sender).ravel(),np.zeros(160)]))
    assert err<2e-15 and abs(d)<1e-14
    print('R=0 rank-one check all 72 ordered pairs × 4 mixed-sign max',err)
    x=rng.normal(size=(8,10))
    p,j=jacobian(w,x)
    z=np.concatenate([p.ravel() for p in w])
    def fn(row):
        net=unpack(row,16,10)
        return (states(net,x)[-1]@net.Wo.T).ravel()
    ref=approx_derivative(fn,z,abs_step=1e-7)
    err=np.max(np.abs(j.reshape(-1,432)-ref))
    print('All logit Jacobian entries central finite differences max',err)
    assert err<1e-6
    c=np.stack([np.diag(q)-np.outer(q,q) for q in p])
    mat=(j.swapaxes(1,2)@c@j).mean(0)
    err=np.max(np.abs(geometry(w,x)-mat))
    print('Explicit softmax covariance vs centered square max',err)
    assert err<1e-10


if __name__=='__main__' and sys.argv[1]=='analytic':
    analytic()


def response():
    from predict import Response
    from spec import rate,STEPS
    rng=np.random.default_rng(972809)
    x=rng.normal(size=(100,36))
    p=np.exp(rng.normal(size=36))
    g=x.T@x/(100*max(p))*350
    h=Response(g,p)
    f=rng.normal(size=(3,36))
    k=h(f)
    m,z=np.zeros_like(f),np.zeros_like(f)
    err=0
    cov=0
    for t in range(STEPS[-1]):
        eta=rate(T0+t)
        m=.9*m+.1*(f-z@g)
        z=z*(1-.001*eta)+eta*p*m
        if t+1 in STEPS:
            a=k[:,np.searchsorted(STEPS,t+1)]
            err=max(err,np.max(abs(z-a)))
            cov=max(cov,np.max(abs(a@f.T-f@a.T)))
    print('Stable spectral response vs explicit all 2048 updates',err,'adjoint symmetry',cov)
    assert max(err,cov)<1e-11
    lam=4/(.1*rate(T0))
    values=Response(np.diag([lam]),np.ones(1))(np.ones(1))[:,0]
    np.testing.assert_allclose(values,[.1*rate(T0)]+[1/lam]*(len(STEPS)-1))
    print('Unstable-mode equilibrium fallback exact')


if __name__=='__main__' and sys.argv[1]=='response':
    response()
