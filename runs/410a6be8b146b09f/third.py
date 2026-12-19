"""Pure three-input signal energy for disjoint P,Q under any sequence length."""
from fractions import Fraction as F
from itertools import combinations
from math import comb

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtri

from signs import labels


def segments(x):
    # x contains the known descending quantiles a,b,c. Break at sign and distance swaps.
    i,j = np.triu_indices(3)
    w = x[:,i]+x[:,j]-1
    w = np.sort(np.c_[np.zeros(len(x)),np.clip(w,0,x[:,2:]),x[:,2]],1)
    return w


def triple(x,n):
    w = segments(x)
    if n==3:
        t = np.zeros((len(x),1))
        mass = np.ones_like(t)
    else:
        t = .5*(w[:,:-1]+w[:,1:])
        mass = np.diff(w**(n-3),axis=1)
    # Original median is the middle known value. Z is the upper or lower one.
    h = 2*x[:,None,:]-1-t[:,:,None]
    s = np.take_along_axis(h,abs(h).argmin(2,keepdims=True),2)[:,:,0]
    contrast = np.sign(s)*mass
    middle = contrast.sum(1)
    high = -(contrast*(x[:,0:1]+x[:,2:3]<1+t)).sum(1)
    return np.stack([high,middle,-middle-high],1)


def project(lines):
    # The ordering of affine cuts can change only where two coincide.
    knots = set()
    for u,v in combinations(lines,2):
        if u[0]!=v[0]:
            knots.add(tuple((p-q)/(v[0]-u[0]) for p,q in zip(u[1:],v[1:])))
    return sorted(knots)


def nodes(cuts,order):
    # Flatten only nonempty intervals.
    i,j = np.where(np.diff(cuts,axis=1)>1e-14)
    l = cuts[i,j]
    h = cuts[i,j+1]
    z,w = leggauss(order)
    axis = .5*(l[:,None]+h[:,None]+(h-l)[:,None]*z)
    weight = .5*(h-l)[:,None]*w
    return np.repeat(i,len(z)),axis.ravel(),weight.ravel()


def quadrature(order):
    half = F(1,2)
    # a boundaries: b,1,2b−c and a sign or distance crossing at cutoff 0,c.
    a_lines = [(1,0,0),(0,0,1),(2,-1,0),(0,0,half),(0,half,half),
               (-1,0,1),(-1,1,1),(0,-1,1)]
    b_lines = project([tuple(map(F,line)) for line in a_lines])
    c_knots = [p for p, in project(b_lines) if 0<=p<=1]
    _,c,wc = nodes(np.array([c_knots],float),order)
    bcuts = np.stack([float(l)*c+float(m) for l,m in b_lines],1)
    idx,b,wb = nodes(np.sort(bcuts.clip(c[:,None],1),1),order)
    c,w = c[idx],wc[idx]*wb
    acuts = np.stack([i*b+float(j)*c+float(k) for i,j,k in a_lines],1)
    idx,a,wa = nodes(np.sort(acuts.clip(b[:,None],1),1),order)
    return np.stack([a,b[idx],c[idx]],1),wa*w[idx]


def energy(n,order):
    x,w = quadrature(order)
    assert abs(6*w.sum()-1)<1e-12
    # Integrate over six observed orderings, sum over the C(n,3) orthogonal components.
    return 6*comb(n,3)*(w @ (triple(x,n)**2).sum(1))


def report():
    x = np.sort(np.random.default_rng(1647981).random((2048,3)),1)[:,::-1]
    yy = labels(ndtri(x))
    delta = np.eye(3)[yy['P']]-np.eye(3)[yy['Q']]
    np.testing.assert_array_equal(delta,triple(x,3))
    # Compare to direct conditional integral with one missing quantile at n4.
    w = np.c_[segments(x),.5*(1+x[:,2]),np.ones(len(x))]
    mid = .5*(w[:,:-1]+w[:,1:])
    rows = np.c_[np.repeat(x,mid.shape[1],axis=0),mid.ravel()]
    # If hidden rank is above c, integrate the sign of that rank and allow the
    # conditional top-three interval cutoff to equal c.
    y = labels(ndtri(rows))
    contrast = (np.eye(4)[y['P']]-np.eye(4)[y['Q']]).reshape(len(x),-1,4)
    direct = np.einsum('ij,ijk->ik',np.diff(w,axis=1),contrast)
    err = abs(triple(x,4)-direct[:,:3]).max()
    assert err < 1e-12
    print('n4 direct conditional integral, unobserved leaders cancel by sign, max err',err)
    print('n, pure three-input energy out of 2, two quadratures agree')
    for n in (3,4,5,10):
        a = energy(n,max(3,n-1))
        b = energy(n,n+1)
        assert abs(a-b)<2e-12
        print(n,round(a,12),abs(a-b))


if __name__=='__main__':
    report()
