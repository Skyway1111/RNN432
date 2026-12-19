"""Exact pick-freeze covariance certification for the length-three odd-cue edit."""
from fractions import Fraction as F
from itertools import permutations, product
from math import atan, factorial, pi, sqrt

import numpy as np


def signals(x):
    # Integer rank magnitudes implement any symmetric continuous input law.
    rows = np.arange(len(x))
    first,middle,last = x.argsort(axis=1).T
    wrong = np.where(abs(x[rows,first])<abs(x[rows,last]),first,last)
    out = np.eye(3,dtype=np.int64)
    y,z = out[middle],out[wrong]
    excluded = np.argmax(abs(x),axis=1)
    even = 3*(y+z)-2
    odd = -np.sign(x[rows,excluded])[:,None]*even
    t = 3*(y-z)
    return [np.hstack((q+t,q-t)) for q in (even,odd)]


def covariance(mask):
    k = 6-mask.bit_count()
    values = np.array(list(permutations(range(1,k+1))),dtype=np.int64)
    signs = np.array(list(product((-1,1),repeat=k)),dtype=np.int64)
    x = (values[:,None,:]*signs).reshape(-1,k)
    new = iter(range(3,k))
    right = [i if mask>>i&1 else next(new) for i in range(3)]
    a,b = signals(x[:,:3])
    aa,bb = signals(x[:,right])
    matrix = a.T@aa
    np.testing.assert_array_equal(matrix,b.T@bb)
    assert np.all(a.sum(0)==0) and np.all(b.sum(0)==0)
    print(f'mask={mask:03b}',len(x),'joint draws, full 6x6 outer-product sum identical')
    return matrix.astype(object)*F(1,36*len(x))


def verify():
    by_subset = {}
    totals = np.full((4,3), F(0),dtype=object)
    for mask in range(8):
        c = covariance(mask)
        for sub,v in by_subset.items():
            if sub&mask==sub:
                c -= v
        by_subset[mask] = c
        yy,yz,zz = [np.trace(v) for v in (c[:3,:3],c[:3,3:],c[3:,3:])]
        assert yy==zz
        totals[mask.bit_count()] += [(yy+yz)/2,(yy-yz)/2,yy]
    expected = [[0,0,0],[F(1,10),0,F(1,10)],[F(1,20),F(1,4),F(3,10)],[F(1,60),F(1,4),F(4,15)]]
    np.testing.assert_array_equal(totals,expected)
    print('n3 order, shared, half-difference, either centered label')
    for j,row in enumerate(totals):
        print(j,*row)
    for n in range(2,257):
        for k in range(1,n):
            a,b = F(k,n),F(k,2*n-k)
            assert F(k,n-k)*(1-2*a+b)==2*(a-b)
    print('common-source covariance identity n=2..256, k=1..n-1 exact')
    beta = lambda a,b: F(factorial(a-1)*factorial(b-1),factorial(a+b-1))
    for n in (3,10):
        s = F(n*n,n-1)
        u,v = [(n-1)**2*b for b in (beta(2*n-3,3),beta(n,n))]
        even,odd = s*((u+v)/2-F(1,n*n)),s*(u-v)/2
        o = even if n==3 else odd*F(3,5)
        print(n,'additive H E odd O powers',even+odd,even,odd,o,'decimals',*[float(x) for x in (even+odd,even,odd,o)])
    print('n3 O common linear power',(12*atan(1/sqrt(2))/pi**1.5)**2/18)
    # Draw three distinct magnitudes from four so the winner can be unobserved.
    x = np.array([np.array(r)*s for r in permutations((1,2,3,4),3) for s in product((-1,1),repeat=3)])
    origin = signals(x)[1]
    for flips in product((-1,1),repeat=4):
        r = np.array(flips)
        new = signals(x*r[abs(x).max(1)-1,None])[1]
        for mask in range(1,8):
            view = x[:,[i for i in range(3) if mask>>i&1]]
            for observed in np.unique(view,axis=0):
                sign = r[abs(observed).max()-1]
                a = new[(view==observed).all(1)].sum(0)
                b = origin[(view==sign*observed).all(1)].sum(0)
                np.testing.assert_array_equal(a,b)
    print('Subset sign-involution check, all 16 maps and 7 nonempty masks, 192 signed orders')


if __name__ == '__main__':
    verify()
