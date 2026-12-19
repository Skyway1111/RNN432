"""Exact marginal rank audit, plus a balanced control with independent third-slot assignment."""
from scipy.special import betaincinv, ndtri
from scipy.stats import hypergeom
import numpy as np
from design import stratified
from rules import FAMS, FREE


def rank_prob(h, g, j, other):
    # Select an observation from one of g families with h visits each.
    # The other 8-g families have j visits. Conditional on its original x,
    # the number of earlier sub-bins follows sampling without replacement.
    n, m = 90*g, 90*other
    cuts = np.unique(np.r_[np.arange(1+h*n)/(h*n), np.arange(1+j*m)/(j*m)])
    x = (cuts[1:]+cuts[:-1])/2
    i, f = np.divmod(x*j*m, 1)
    t, s = np.divmod(i.astype(int), m)
    a, b = np.divmod((x*h*n).astype(int), n)
    base = g*a + other*t
    p = np.zeros(g*h+other*j)
    for u in range(g):
        same = hypergeom.pmf(u, n-1, b, g-1)
        for v in range(other+1):
            # Piecewise linear weights on each interval, midpoint integrates exactly.
            q = (1-f)*hypergeom.pmf(v, m, s, other) + f*hypergeom.pmf(v, m, s+1, other)
            np.add.at(p, base+u+v, np.diff(cuts)*same*q)
    return p


def audit():
    for n in (1,4,16,64):
        m = 9*n
        h, r = divmod(m,8)
        if not r:
            print("n", n, "all families equally represented, independent rank bins by exchangeability")
            continue
        p = np.array([rank_prob(h,8-r,h+1,r), rank_prob(h+1,r,h,8-r)])
        weights = np.array([(8-r)*h, r*(h+1)]) / m
        np.testing.assert_allclose(weights @ p, 1/m, atol=1e-12, rtol=0)
        diff = p-1/m
        chi2 = weights @ ((1+m*(diff@diff.T))**10-1) @ weights
        # Two axes give a lower TV bound, all ten coordinates a chi-square upper.
        tv2 = np.abs((diff.T*weights) @ diff).sum()/2
        print("n",n,"max rank-law departure given multiplicity", np.abs(diff).max(),
              "TV lower/upper",tv2,np.sqrt(chi2)/2, "bounded weighted-miss shift",1.3*np.sqrt(chi2)/2)


def fixed(n, gen):
    # Random third-slot permutations independent of all ten within-pair Latin axes.
    m = 9*n
    extra = gen.permuted(np.broadcast_to(np.arange(8),(90,8)),axis=1)
    fam = np.repeat(np.arange(720), (m//8 + (extra < m%8)).ravel())
    u = stratified(gen, 90, m, 10).reshape(10,-1)
    top, second, third = FAMS[fam].T
    z = betaincinv(8,3,u[0])
    t = np.sqrt(1-u[1]**1.3)
    small = (1-t)/2
    diff = (2*u[2]-1)*t
    rows = np.arange(len(fam))
    c = np.empty((len(rows),10))
    c[rows,top] = z+(1-z)*(2*small+np.abs(diff))
    c[rows,second] = z+(1-z)*(small+np.maximum(diff,0))
    c[rows,third] = z
    c[rows[:,None],FREE[fam]] = z[:,None]*u[3:].T
    perm = gen.permutation(len(rows))
    x = ndtri(c[perm])
    spec = np.tile(np.array([1,9],np.int32),(len(x),1))
    trial = np.column_stack([x[:,9],second[perm],np.ones(len(x))])
    return x,spec,trial,1.3*u[1,perm]**.3


if __name__ == "__main__":
    audit()
