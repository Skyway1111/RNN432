"""Checks independent of the scored forecasts and decisions."""
from scipy.integrate import quad
import torch
from analytic import counterexample
from projection import *
from az import model


def gradients():
    r=rng(5617000)
    errors=[]
    for b in range(6):
        w=weights(b,3,.004,True)
        c=contexts(r.standard_normal((128,10)))
        z=r.standard_normal((128,32,7))
        x=c.inputs(z)
        W0=model.W(*unpack(w))
        v=model.logits([W0],torch.tensor(x.reshape(1,-1,10)))[0]
        pred,lab=panel(w,x)
        np.testing.assert_array_equal(v.argmax(1).numpy(),pred.ravel())
        np.testing.assert_array_equal(lab,x.argsort(2)[:,:,-2])
        wi,R,O=map(torch.tensor,W0)
        Y=torch.as_tensor(c.y)
        ii=torch.arange(c.n)
        def differentiate(fn):
            h=torch.zeros(c.n,16,dtype=torch.float64)
            v=torch.zeros(c.n,7,dtype=torch.float64,requires_grad=True)
            B=fn(torch.special.ndtr(v))
            X=torch.zeros(c.n,10,dtype=torch.float64)
            X[ii[:,None],c.top.copy()]=torch.from_numpy(c.v)
            X[ii[:,None],c.free]=torch.special.ndtri(B)
            for V in X.T:
                h=torch.relu(h@R.T+V[:,None]*wi)
            L=h@O.T
            mask=torch.arange(10)[None]==Y[:,None]
            margin=L[ii,Y]-L.masked_fill(mask,-torch.inf).amax(1)
            return margin.detach().numpy(),torch.autograd.grad(margin.sum(),v)[0].numpy()
        p=torch.from_numpy(c.p[:,None])
        def check(a,beta,a2,b2):
            errors.append([np.max(abs(a-a2)),np.max(abs(beta-b2))])
            np.testing.assert_allclose(a,a2,atol=1e-9)
            np.testing.assert_allclose(beta,b2,atol=1e-9)
        a,beta,rv,route=anchor(w,c)
        check(a,beta,*differentiate(lambda v:p*v))
        for lower in [True,False]:
            q=np.minimum(.5/c.p,1.)
            lo,hi=(np.zeros(c.n),q) if lower else (np.where(q==1.,0.,q),np.ones(c.n))
            def fraction(v):
                uu=torch.from_numpy(lo)+v[:,0]*torch.from_numpy(hi-lo)
                return p*torch.cat([uu[:,None],v[:,1:]],1)
            check(*anchor(w,c,(lo,hi))[:2],*differentiate(fraction))
        for bins,depth in [(4,1),(2,2)]:
            aa,bb=rank_anchors(w,c,bins,depth)
            for group in range(aa.shape[1]):
                k,t=divmod(group,6) if depth==2 else (group,None)
                box,j=divmod(k,7)
                if depth==2:
                    t+=t>=j
                def transform(v):
                    f4=((v[:,j]+box)/bins)**(1/7)
                    g=f4*v[:,t]**(1/6) if depth==2 else f4
                    return p*torch.stack([f4 if m==j else g if m==t else g*v[:,m] for m in range(7)],1)
                check(aa[:,group],bb[:,group],*differentiate(transform))
        # A change of hidden coordinates cannot change this projection.
        perm=r.permutation(16)
        s=2.**r.integers(-3,4,16)
        u,V,B=unpack(w)
        wg=np.r_[u[perm]*s,(V[perm][:,perm]*s[:,None]/s[None,:]).ravel(),(B[:,perm]/s).ravel()]
        check(a,beta,*anchor(wg,c)[:2])
        # Orthogonal redraws preserve projection. Test branch changes independently below.
        e=r.standard_normal(z.shape)
        copy=fix(z,e,unit(beta))
        assert np.max(abs(((copy-z)*unit(beta)[:,None,:]).sum(2)))<1e-12
        gg,v=mapped(c,z,4)
        m=dict(rank_copy(w,c,z,e))
        h,t=mapped(c,m['groupA'],4)
        np.testing.assert_array_equal(gg,h)
        A,B=rank_anchors(w,c,4)
        assert np.max(abs(((t-v)*unit(B[c.i[:,None],gg])).sum(2)))<1e-9
        # Euler equality on the frozen route checks all layer orientations.
        x0=c.assemble(np.broadcast_to(Q(c.p[:,None]*.5),(c.n,7)))
        a0,G,r0,_=score(w,x0,c.y,True)
        np.testing.assert_allclose(np.sum(G*x0,1),a0,atol=2e-11)
    print('independent torch decisions',128*32*6,'gradient/gauge rows',128*len(errors),'maximum absolute error margin,beta',np.max(errors,0))


def integrals():
    r=rng(5617001)
    w=W[0]
    c=contexts(r.standard_normal((1000,10)))
    a,b,rival,mask=anchor(w,c)
    d,g=second(w,c,mask,rival)
    ids=np.argsort(abs(a/norm(b)))[:64]
    ph=lambda t: np.exp(-t*t*.5)/np.sqrt(2*np.pi)
    one=[];two=[]
    for i in ids:
        xi=a[i]/norm(b)[i]
        eta=d[i]/norm(g)[i]
        for k in [.25,.5,2.]:
            ds=quad(lambda v: ph(v)*F((xi+v)/k),-np.inf,np.inf,epsabs=1e-13,epsrel=1e-13)[0]
            one.append(abs(ds-F(xi/np.hypot(1,k))))
        x,y=np.array([xi,eta])/np.hypot(1,.5)
        rr=np.dot(unit(b)[i],unit(g)[i])/1.25
        est=bvn(np.array([x]),np.array([y]),np.array([rr]))[0]
        ds=quad(lambda v: ph(v)*F((y-rr*v)/np.sqrt(1-rr**2)),-np.inf,x,epsabs=1e-13,epsrel=1e-13)[0]
        two.append(abs(est-ds))
    print('quadrature one and joint probit max',max(one),max(two))
    assert max(one+two)<1e-11


if __name__=='__main__':
    counterexample()
    gradients()
    integrals()
