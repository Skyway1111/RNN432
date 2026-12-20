"""Independent checks of nonlinear and orbit means."""
from itertools import permutations
from scipy.integrate import quad_vec
from scipy.special import roots_legendre
from shapes import polynomial,spline,breaks,axes,KNOTS
from transfer import rotate,anti
from orbit import anchor_rank,assemble,unravel,GROUP
from control import *


def quadrature():
    r=rng(5619100)
    w=W[2]
    pool=contexts(r.standard_normal((1024,10)))
    a,b,_,_=anchor(w,pool)
    take=np.argsort(abs(a)/norm(b))[:16]
    c=Context(*(u[take] for u in pool))
    z=r.standard_normal((c.n,128,7))
    aa,bb,dd=axes(w,c)
    val=breaks(w,c,KNOTS)
    f,wts=roots_legendre(96)
    pts=np.r_[0,F(KNOTS),1]
    u=(pts[:-1,None]+np.diff(pts)[:,None]*(1+f)*.5).ravel()
    mass=(np.diff(pts)[:,None]*wts*.5).ravel()
    for method in ['curve','poly']:
        est,d=spline(w,c,z,KNOTS) if method=='curve' else polynomial(aa,bb,dd,z)
        errs=[];vs=[]
        for i in range(c.n):
            if method=='curve':
                def direct(j,q):
                    return np.interp(q,F(KNOTS),val[i,j])-aa[i]
                table=np.array([direct(j,u) for j in range(7)])
                mean=aa[i]+(table@mass).sum()
                sd=np.sqrt(((table**2@mass)-(table@mass)**2).sum())
                margin=aa[i]+sum(direct(j,F(z[i,:,j])) for j in range(7))
            else:
                mean=aa[i]+dd[i].sum()
                sd=np.sqrt(bb[i]@bb[i]+2*dd[i]@dd[i])
                margin=aa[i]+z[i]@bb[i]+(z[i]**2)@dd[i]
            odd=np.arange(1,20,2)
            t=odd*np.pi/8
            coeff=2*np.exp(-t*t/8)/(np.pi*odd)
            freq=t/max(sd,abs(mean)/4)
            if method=='curve':
                chars=np.exp(1j*freq[:,None,None]*table[None,:,:])@mass
                chars=np.prod(chars,axis=1)
            else:
                def integrand(x):
                    univ=bb[i]*x+dd[i]*x*x
                    return np.exp(1j*freq[:,None]*univ)*np.exp(-x*x/2)/np.sqrt(2*np.pi)
                chars=np.prod(quad_vec(integrand,-11,11,epsabs=1e-12,epsrel=1e-12)[0],axis=1)
            m=.5+coeff@np.imag(chars*np.exp(1j*freq*aa[i]))
            h=.5+coeff@np.sin(freq[:,None]*margin)
            errs.append(abs(m-est[i]))
            vs.append(np.max(abs(h-m-d[i])))
        print(method,'16 contexts x 128 residuals, independent quadrature maximum m,D errors',max(errs),max(vs))
        assert max(errs+vs)<1e-10


def group_check():
    w=W[1]
    r=rng(5619101)
    base=contexts(r.standard_normal((1,10)))
    order=np.repeat(np.array(list(permutations(range(7)))),4,axis=0)
    k=np.tile(np.arange(4),5040)
    c=Context(*(np.repeat(t,len(k),axis=0) for t in base))
    a,b=anchor_rank(w,c,order,k)
    v=r.standard_normal((len(k),7))
    x=assemble(c,order,k,v)[0]
    z=Q(F(x[c.i[:,None],c.free])/c.p[:,None])
    ii,kk,u=unravel(F(z))
    assert np.array_equal(ii,order) and np.array_equal(k,kk)
    np.testing.assert_allclose(v,u,atol=1e-9)
    np.testing.assert_allclose(anti(c,Q(F(anti(c,z)[c.i[:,None],c.free])/c.p[:,None])),x,atol=1e-9)
    # Independent permutation lookup makes the equal-weight cancellation explicit.
    index={(*p,k0):i for i,(p,k0) in enumerate(zip(order,k))}
    maps=[]
    for perm,flip in zip(GROUP,[0,3,2,1]):
        maps.append(np.array([index[(*p[perm],k0^flip)] for p,k0 in zip(order,k)]))
    ids=np.array(maps)
    assert all(np.array_equal(t[t],c.i) for t in ids)
    assert np.array_equal(ids[1][ids[2]],ids[3])
    outer=.425*(F(a)-F(a[ids[1]]))
    m=F(a/np.linalg.norm(b,axis=1)/np.sqrt(1.25))
    h=F((a+np.sum(v*b,axis=1))/(np.linalg.norm(b,axis=1)*.5))
    d=.65*(h-m)+outer
    np.testing.assert_allclose(d,rotate(w,c,z),atol=1e-9)
    assert np.max(abs(outer+outer[ids[1]]))==0.
    o=m-m[ids].mean(0)
    assert np.max(abs(o[ids].sum(0)))<1e-14
    print('all 20160 rank-bin branches, involutions and 4-way permutations. max orbit sum',np.max(abs(o[ids].sum(0))))
    # Independent directional derivatives with exact frozen-rival, frozen-mask logit evaluation.
    subset=np.arange(256)
    cc=Context(*(t[subset] for t in c))
    v=v[:256]
    eps=2e-5
    x0=assemble(cc,order[subset],k[subset])[0]
    _,G,_,_=score(w,x0,cc.y,True)
    xx=[assemble(cc,order[subset],k[subset],sign*eps*v)[0] for sign in (-1,1)]
    dz=np.sum((xx[1]-xx[0])*G,axis=1)/(2*eps)
    diff=np.max(abs(np.sum(b[:256]*v,axis=1)-dz))
    print('rank sequence pooled chain rule vs central differences',diff)
    assert diff<1e-7


if __name__=='__main__':
    quadrature()
    group_check()
