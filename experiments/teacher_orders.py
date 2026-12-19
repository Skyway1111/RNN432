"""How much do two disjoint teachers agree at each interaction order?

Finding: research/findings/orders.md
"""
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations
from math import comb, factorial

import numpy as np
import sympy as sp
from scipy.special import ndtri

from az import orders, teachers


@cache
def moment(powers):
    """Monomial on z >= 0, sum (j+1) z_j <= 1."""
    ans = F(1, factorial(len(powers)+sum(powers)))
    for j, k in enumerate(powers, 1):
        ans *= F(factorial(k), j**(k+1))
    return ans


def integrate(p):
    return sum(F(int(c.p), int(c.q))*moment(w) for w, c in p.terms())


def energy(n, k):
    """Sum over k-subsets of squared conditional N, squared contrast and their product."""
    if k == n:
        return F(n-1, n), F(2), F(1)
    L = n-k
    # The two largest observed values give the only nonzero observed posteriors for N.
    aa = F(2*L*L*k, (k+2*L-2)*(k+2*L-1)*(k+2*L))
    bb = F(k*(k-1), (k+2*L-1)*(k+2*L))
    ab = F(L*k*(k-1), (n-1)*(k+2*L-1)*(k+2*L))
    norm = comb(n, k)*(aa+bb+(1-2*F(k, n)+aa+bb+2*ab)/L-F(1, n))
    if k == 1:
        return norm, F(0), F(0)

    dim = min(3, k)
    axes = sp.symbols('x:3')[:dim]
    z = [sp.Poly(x, *axes, domain=sp.QQ) for x in axes]
    gaps = [sum(z[i:]) for i in range(dim)]
    zero = 0*z[0]
    squared = cross = 0
    for order in permutations(range(dim)):
        # Sort the gaps 1-a, b-c and c to make the posterior polynomial.
        u, v, c = [gaps[i] for i in order]+([zero] if dim == 2 else [])
        a, b = 1-u, v+c
        s = b-u
        high = order[1] < order[0]
        h = s if high else c
        shift = L*(a-b)*s**(L-1) if high else zero
        f = (L-1)*b**L-L*(2*a-1)*b**(L-1)+h**L-c**L+shift
        e = h**L-shift
        A, B = L*u*a**(L-1), b**L
        # Integrate the k−3 smaller observations. The third-place event restricts each to (0, c−u).
        mass = c**(k-dim)
        g = (c-u)**(L+k-3) if dim == 3 and order[2] < order[0] else zero
        squared += integrate(mass*(L*(f*f+e*e)+(f+e)**2)+2*L*g*(f+(c-u)**L))/L
        cross += integrate(mass*(L*(A*f+B*e)-(f+e)*(1-A-B))+L*A*g)/L
    mul = comb(n, k)*factorial(k)//factorial(k-dim)
    return norm, mul*squared, mul*cross


def spectrum(n):
    out = []
    for k in range(1, n+1):
        v = np.array(energy(n, k), dtype=object)
        for j, prev in enumerate(out, 1):
            v -= comb(n-j, k-j)*prev
        out.append(v)
    a, d, r = np.stack(out).T
    b, c = a+d-2*r, a-r
    assert sum(a) == sum(b) == F(n-1, n) and sum(c) == -F(1, n) and sum(d) == 2
    assert all((a >= 0) & (b >= 0) & (d >= 0) & (a*b >= c*c))
    return a, b, d, c


def posterior(x, n):
    """Given the first k uniform quantiles, compute N and N−Z posteriors by position."""
    m, k = x.shape
    if k == n:
        y = teachers.labels(ndtri(x))
        a, b = (np.eye(n)[y[name]] for name in 'NZ')
        return np.stack([a-1/n, a-b], 1)
    L = n-k
    order = x.argsort(axis=1)[:, ::-1]
    a, b, c, d = np.pad(np.take_along_axis(x, order[:, :4], 1), ((0, 0), (0, max(0, 4-k)))).T
    y = np.zeros((m, 2, n))
    i = np.arange(m)
    y[i, 0, order[:, 0]] = L*(1-a)*a**(L-1)
    if k >= 2:
        y[i, 0, order[:, 1]] = b**L
        s = a+b-1
        h = np.maximum(s, c)
        shift = L*(a-b)*(s > c)*np.maximum(s, 0)**(L-1)
        g = (a+c > 1+d)*np.maximum(a+c-1, 0)**L
        y[i, 1, order[:, 0]] = (L-1)*b**L-L*(2*a-1)*b**(L-1)+h**L-c**L+shift+g
        y[i, 1, order[:, 1]] = h**L-shift
        if k >= 3:
            y[i, 1, order[:, 2]] = -g
    y[:, :, k:] = (([1, 0]-y.sum(2))/L)[:, :, None]
    y[:, 0] -= 1/n
    return y


def verify(n):
    """Compare the fast projection with all subsets and integrate out every next observation."""
    x = np.random.default_rng(864720+n).random((64, n))
    z = ndtri(x)
    a, d = orders.project(z)
    np.testing.assert_allclose(d[:, 1], teachers.pairs(z), atol=1e-12, rtol=0)
    fast = np.stack([a, d], axis=1)
    nodes, weights = np.polynomial.legendre.leggauss((n+1)//2)
    subset = tower = 0.
    for k in range(1, n+1):
        target = np.zeros((len(x), 2, n))
        for ix in combinations(range(n), k):
            col = [*ix, *sorted(set(range(n))-set(ix))]
            target[:, :, col] += posterior(x[:, ix], n)
        actual = sum(comb(n-j, k-j)*fast[:, :, j-1] for j in range(1, k+1))
        subset = max(subset, abs(actual-target).max())
        if k == n:
            continue
        for v, ref in zip(x[:, :k], posterior(x[:, :k], n)):
            knots = np.r_[0, 1, v, 1-v, (v[:, None]+v-1).ravel(), (1+v[:, None]-v).ravel()]
            t = np.unique(knots.clip(0, 1))
            y = (t[:-1, None]+np.diff(t)[:, None]*(1+nodes)/2).ravel()
            p = (np.diff(t)[:, None]*weights/2).ravel()
            after = posterior(np.column_stack([np.tile(v, (len(y), 1)), y]), n)
            tower = max(tower, abs(np.einsum('i,ijk->jk', p, after)-ref).max())
    assert subset < 1e-10 and tower < 1e-12
    print(f'n={n} max absolute error, subset sums {subset:.3g}, tower {tower:.3g}')


if __name__ == '__main__':
    for n in (3, 4, 5, 10):
        verify(n)
        print('order, exact squared contrast, N power, Z power, contrast fraction, inner product, cosine')
        for k, (a, b, d, c) in enumerate(zip(*spectrum(n)), 1):
            print(k, d, *np.round([float(a), float(b), float(d/2), float(c), float(c)/np.sqrt(float(a*b))], 9))
