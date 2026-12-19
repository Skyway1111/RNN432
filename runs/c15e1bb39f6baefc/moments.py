"""Exact lower bound for the native second moment, and low-degree label geometry."""
from fractions import Fraction
from math import factorial, sqrt

import numpy as np

from az.field import terms
from core import teachers


def lower():
    # Φ(x) <= 1/2 + (2/5) times the integral of an even Taylor upper bound.
    total = Fraction()
    for j in range(1, 51):
        x = Fraction(j,20)
        area = sum((-1)**k*x**(2*k+1)/(2**k*factorial(k)*(2*k+1)) for k in range(19))
        u = min(1, Fraction(1,2) + Fraction(2,5)*area)
        total += Fraction(2*j-1,400)*(1-10*u**9+9*u**10)
    assert total > 1
    print('n10 finite rational lower on E[X_N²], rounded down', int(total*10**8)/10**8)


def projection(n):
    mu, nu = terms(n)[:2]
    x = np.random.default_rng(929800+n).normal(size=(2**18, n))
    y = teachers(x)
    i = np.arange(len(x))
    e1, e2 = mu**2/(n-1), (nu-1)**2/(2*(n-1))
    print('n', n, 'mu,nu, linear energy, diagonal energy', mu, nu, e1, e2)
    b = (1-nu)/sqrt((n-1)*(n-2))
    for k in ('NZH' if n==10 else 'NZ'):
        sample = 1+(x[i,y[k]]-x[i,y['N']])*x.sum(1)
        se = sample.std(ddof=1)/np.sqrt(len(x))
        kappa = 2*nu-1 if n==3 and k=='Z' else sample.mean()
        if n==3:
            assert abs(kappa-sample.mean()) <= 5*se
        a = (kappa-nu)/sqrt((n-1)*(n-2))
        cosine = (e1+e2+a*b)/sqrt((e1+e2+a*a)*(e1+e2+b*b))
        if n==3 and k=='Z':
            assert abs(cosine+1/3)<1e-12
        print(k, 'kappa iid, SE, used, pair energy, cosine through degree 2 vs native',
              sample.mean(), se, kappa, a*a, cosine)


if __name__=='__main__':
    lower()
    for n in (3, 10):
        projection(n)
