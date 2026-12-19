"""Independent two-input posteriors for all three sign teachers, n >= 3."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtri

from az import teachers
from signs import labels


def posterior(a,b,n):
    """Quantiles a > b. Coordinates of E[Δ | a,b] at those two positions, then k1,k2,k3."""
    A,B,D = 2*a-1,2*b-1,a+b-1

    def j(t,lam):
        r = np.clip(t,0,b)
        if n==3:
            return np.where(r>0,lam,0.)
        return r**(n-3)*((n-2)*lam-(n-3)*r)
    low = j(D,B)
    high = j(D,A)-j(b,A)
    k1low = 4*j(B,B)-2*low-j(D,A)
    k1high = low-j(b,B)-4*j(A,A)+2*j(D,A)+2*j(b,A)
    z = np.zeros_like(low)
    return np.moveaxis(np.array([[k1high,k1low],[high,low],[z,z]]), (0,1), (-2,-1))


def conditional_check():
    """Direct finite sign/rank integration on a normalized top-three interval."""
    rng = np.random.default_rng(1647951)
    a,b = np.sort(rng.uniform(size=(512,2)), axis=1)[:,::-1].T
    # The conditional law of |2U-1| is uniform. Pick one midpoint per constant cell.
    t = np.sort(np.stack([abs(2*a-1),abs(2*b-1)]),axis=0)
    edges = np.vstack([np.zeros_like(a),t,np.ones_like(a)])
    oracle = np.zeros((len(a),3,2))
    for l,r in zip(edges,edges[1:]):
        for s in (1,-1):
            x = np.stack([a,b,.5+s*(l+r)/4],1)
            y = labels(ndtri(x))
            for k,(i,j) in enumerate(('LD','NZ','PQ')):
                oracle[:,k,:] += (r-l)[:,None]/2*(np.eye(3)[y[i]]-np.eye(3)[y[j]])[:,:2]
    err = np.max(abs(oracle-posterior(a,b,3)))
    assert err < 2e-14
    print('n3 conditional direct 6-interval check max abs discrepancy',err)
    for n in (3,4,5,10):
        p = posterior(a,b,n)
        assert np.all(p[:,2]==0)
        nz = np.column_stack(teachers.conditional(a,b,n))
        diff = abs(p[:,1]-nz).max()
        assert diff < 2e-14
        if n==3:
            continue
        # Average the n3 expression over the second-largest hidden quantile w below b.
        v = np.stack([np.zeros_like(a),2*b-1,a+b-1,2*a-1,b]).clip(0,b)
        h = np.zeros_like(p)
        nodes,weights = leggauss(n)
        for lo,hi in zip(v,v[1:]):
            for x,w in zip(nodes,weights):
                z = .5*(hi+lo+x*(hi-lo))
                density = (n-2)*(n-3)*(1-z)*z**(n-4)
                f = posterior((a-z)/(1-z),(b-z)/(1-z),3)
                h += (w*.5*(hi-lo)*density)[:,None,None]*f
        assert abs(h-p).max() < 3e-14
        print('n',n,'two-input vs az.teachers, direct V quadrature',diff,abs(h-p).max())


def pair_energy(n, count):
    # On each of these triangles/trapezoids, the integrand incl Jacobian is polynomial.
    x,w = leggauss(count)
    score = np.zeros(3)
    knots = [0,1/3,.5,1]
    for lo,hi in zip(knots,knots[1:]):
        b = (lo+hi+x*(hi-lo))/2
        cut = np.sort(np.stack((b, .5+0*b, 1-b, (1+b)/2, 1+0*b)).clip(b,1),axis=0)
        for l,r in zip(cut,cut[1:]):
            a = .5*(l+r+x[:,None]*(r-l))
            p = posterior(a,b,n)
            value = (p**2).sum(-1)+p.sum(-1)**2/(n-2)
            score += (value*(w[:,None]*w*(hi-lo)*(r-l)/4)[:,:,None]).sum((0,1))
    return n*(n-1)*score


def report():
    conditional_check()
    print('n total pure pair energy k1 k2 k3 of total Δ energy 2')
    for n in (3,4,5,10):
        h = pair_energy(n,n)
        np.testing.assert_allclose(h,pair_energy(n,n+5),rtol=0,atol=4e-14)
        if n==3:
            np.testing.assert_allclose(h,[1,1,0],rtol=0,atol=1e-14)
        print(n,*np.round(h,12))


if __name__=='__main__':
    report()
