"""Exact local projections on independently sampled finite products."""
from math import comb

import numpy as np
from scipy.linalg import helmert
from model import center, norm2


def estimate(x,d=1):
    x,d = np.broadcast_arrays(np.asarray(x,dtype=float),d)
    m = x.mean(axis=0)/d.mean(axis=0)
    return m, (x-d*m).std(axis=0,ddof=1)/(np.sqrt(len(x))*d.mean(axis=0))


def fmt(x,d=1):
    m,se = estimate(x,d)
    return f'{m:.6f}({se:.6f})'


def ce(z,y):
    delta = z-z.max(-1,keepdims=True)
    return np.log(np.exp(delta).sum(-1))-np.take_along_axis(delta,y[...,None],-1)[...,0]


def product_inputs(sites):
    b,n,q = sites.shape
    indices = np.arange(q**n)
    cols = [(indices//(q**(n-1-t)))%q for t in range(n)]
    x = np.stack([sites[:,i,a] for i,a in enumerate(cols)],axis=-1)
    degree = np.count_nonzero(cols,axis=0)
    return x, degree


def product_logits(w,sites):
    wi,wh,wo = w
    b,n,q = sites.shape
    h = np.maximum(sites[:,0,:,None]*wi,0)
    for t in range(1,n):
        h = np.maximum((h @ wh.T)[:,:,None]+sites[:,t,None,:,None]*wi,0).reshape(b,-1,len(wi))
    return center(h @ wo.T)


def transform(z,n,q,inverse=False):
    h = helmert(q,full=True)
    if inverse:
        h = h.T
    a = z
    for j in range(n):
        a = h @ a.reshape(-1,q,q**j*z.shape[-1])
    return a.reshape(z.shape)


def inversion(n,q):
    # Polynomial substitution (q t - 1)/(q-1), form each numerator as an integer.
    return np.array([[comb(s,k)*q**k*(-1)**(s-k)/(q-1)**s if k<=s else 0.
                      for k in range(n+1)] for s in range(n+1)])


def tail(n,q,r=2):
    return np.array([((q-1)**s-sum(comb(s,k)*q**k*(-1)**(s-k)
                                   for k in range(min(r,s)+1)))/(q-1)**s
                     for s in range(n+1)])


def decompose(z,q,degree):
    b,m,n = z.shape
    coeff = transform(z,n,q)
    power = norm2(coeff)/m
    energy = np.array([np.bincount(degree,v,minlength=n+1) for v in power])
    return coeff,energy


def project(coeff,q,degree,r):
    return transform(coeff*(degree<=r)[None,:,None],coeff.shape[-1],q,True)


def label_mass(n):
    """Exact up to roundoff. Gauss-Legendre integrates the polynomials through degree 2n."""
    from numpy.polynomial.legendre import leggauss
    z,w = leggauss(n+2)
    v,w = (z+1)/2,w/2
    a = (n-1)*(1-v)*v**(n-2)
    v1 = n*(w @ (a*a+(1-a)**2/(n-1))-1/n)
    b = (v[:,None]*v[None,:])**(n-2)
    a = ((n-2)*(1-v)*v**(n-3))[:,None]
    m = (a*a+b*b+(1-a-b)**2/(n-2)) @ w
    v2 = comb(n,2)*(2*((w*v) @ m)-1/n-2*v1/n)
    return np.array([v1,v2,1-1/n-v1-v2])


def local(z,q,degree,y):
    n = z.shape[-1]
    c,e = decompose(z,q,degree)
    g = project(c,q,degree,2)
    # Keep exact ties when the projection is the identity.
    h = z if n==3 else project(c,q,degree,3)
    base,triple = z.argmax(-1),h.argmax(-1)
    if n==3:
        tol = np.max(abs(z),axis=(1,2),keepdims=True)*1e-12
        def winner(a):
            return (a>=a.max(-1,keepdims=True)-tol).argmax(-1)
        tied = (z==z.max(-1,keepdims=True)).sum(-1)>1
        near = (g>=g.max(-1,keepdims=True)-tol).sum(-1)>1
        audit = [tied.mean(1),near.mean(1)]
    else:
        def winner(a):
            return a.argmax(-1)
        audit = []
    pair = winner(g)
    r = z-g
    rotated = ((pair==y).mean(1)+sum((winner(z-np.roll(r,k,-1))==y).mean(1) for k in range(1,n)))/n
    return np.column_stack([e, (base==y).mean(1),(pair==y).mean(1),(triple==y).mean(1),
                            rotated,(base!=pair).mean(1),ce(z,y).mean(1),ce(g,y).mean(1),
                            ce(h,y).mean(1),*audit])


def products(weights,n,q,count,seed,labels=True):
    rng = np.random.default_rng(seed)
    batch = max(1,32768//q**n)
    stats = [[] for w in weights]
    truth = []
    for start in range(0,count,batch):
        sites = rng.normal(size=(min(batch,count-start),n,q))
        x,degree = product_inputs(sites)
        y = np.argsort(x,axis=-1)[...,-2]
        if labels:
            truth.append(decompose(np.eye(n)[y]-1/n,q,degree)[1])
        for w,rows in zip(weights,stats):
            rows.append(local(product_logits(w,sites),q,degree,y))
    return np.array([np.concatenate(row) for row in stats]), np.concatenate(truth) if labels else None
