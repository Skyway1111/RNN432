"""Sharp homogeneous supremum. Bound its value from both sides without quadrature assumptions."""
import sys
from math import gamma

import numpy as np
from scipy.special import gammaincinv, ndtr, roots_legendre

from bound import bounds
from cases import ci, rng
from run import cost


def rule(k, nodes=48):
    x,w = roots_legendre(nodes)
    r = 7*(1+x)
    density = r**(k-1) * np.exp(-r*r/2) * 2**(1-k/2) / gamma(k/2)
    weights = 7*w*density
    assert abs(weights.sum()-1)<1e-11
    return r, weights


def masses(u, m, s, r):
    a = ndtr(m*r)
    return u*(1-a)*a**(u-1), ndtr(s*r)**u


def radius(x, b):
    # One-sided product bound and Hoeffding, each with 7 cuts x 2 tails.
    n, lam, t = len(x), .25, np.log(28/.05)
    c = lam / (2 * (1 - lam*b))
    return min(b*np.sqrt(t/(2*n)), (t/(n*lam)+c*x.var())/(1-c*b))


def bracket(k, size, seed, reps=32):
    u = 10-k
    D = float(bounds(10,k)[0])
    random = rng(seed)
    radii, weights = rule(k)
    batches = []
    for start in range(0,size,4096):
        b = min(4096,size-start)
        x = random.standard_normal((b,k))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        s,m = np.partition(x,-2,axis=1)[:,-2:].T[:,:,None]
        h,l = masses(u,m,s,radii)
        h,l = h @ weights, l @ weights
        # Shared shift within a ray. Each radius bin has its correct conditional law.
        q = (random.random((b,1)) + np.arange(reps))/reps
        r = np.sqrt(2*gammaincinv(k/2,q))
        H,L = masses(u,m,s,r)
        delta = H-L
        # Regrets of predicting H vs L for the whole ray, above the best choice for each r.
        high = np.maximum(-delta,0).mean(1)
        low = np.maximum(delta,0).mean(1)
        lower = np.minimum(high,low)
        upper = np.where(h>=l,high,low)
        assert np.all((0 <= lower) & (lower <= .5) & (lower <= upper) & (upper <= 1))
        batches.append(np.stack((lower,upper,np.minimum(h,l),h>=l,np.minimum(H,L).mean(1)),1))
    lower,upper,direct,choose,check = np.concatenate(batches).T
    lo = D + lower.mean() - radius(lower, .5)
    hi = D + upper.mean() + radius(upper, 1)
    print(f"k={k} N={size} seed={seed} R={reps} D={D:.10f} stratified D check", ci(check),
          "P(choose H)", f"{choose.mean():.5f}", "direct quadrature D_ray", ci(direct))
    print("  D+lower",ci(D+lower),"D+upper",ci(D+upper),"gap",f"{(upper-lower).mean():.9g}",
          "simultaneous D_ray",f"[{lo:.8f},{hi:.8f}]",
          "additive ceiling",f"[{1-hi/2:.8f},{1-lo/2:.8f}]")
    cost(f"rays k{k}")
    return lo, hi


def attain(size, seed):
    random = rng(seed)
    k, u = 7, 3
    x = random.standard_normal((size,k+u))
    y = x.argsort()[:,-2]
    idx = np.arange(size)
    a,b = x[:,:k].argsort()[:,-2:][:,::-1].T
    r,w = rule(k)
    def classify(x, eps):
        length = np.linalg.norm(x[:,:k],axis=1)
        m,s = x[idx,a], x[idx,b]
        h,l = masses(u,(m/length)[:,None],(s/length)[:,None],r)
        prefer = np.where((h-l) @ w > 0,a,b)
        mid, top = (m+s)/2, x[:,k:].max(1)
        if eps is None:
            length = np.ones_like(length)
            mid, top = (.5+np.arctan(v)/np.pi for v in (mid,top))
        else:
            mid, top = eps*mid, eps*top
        slope = (1+np.arange(k))/(k+1)
        scores = np.broadcast_to(-length[:,None],(size,k)).copy()
        scores[idx,prefer] = length
        good = a>b
        scores[idx[good],a[good]] = ((slope[b]-slope[a])*mid)[good]
        scores[idx[good],b[good]] = 0
        scores += top[:,None]*slope
        return np.where(y>=k,y,scores.argmax(1))
    print(f"Attainment check n=10 k=7 iid N={size} seed={seed} true suffix veto")
    scaled = x * (2**random.uniform(-4,4,(size,1)))
    for eps in (None,16.,4.,1.,.25):
        pred = classify(x,eps)
        assert np.array_equal(pred,classify(scaled,eps))
        print("  decision-only" if eps is None else f"  homogeneous epsilon={eps}",
              "accuracy",ci(pred==y),"scale disagreements=0")


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    attain(1024 if smoke else 131072,470999 if smoke else 562007)
    results = {k: bracket(k, 2048 if smoke else 2**(20 if k==7 else 18),
                          470999 if smoke else 751000+k) for k in range(2,9)}
    results[9] = bounds(10,9)
    print("k=7 separated", results[7][0] > max(hi for k,(_,hi) in results.items() if k != 7))
