"""One population-geometry choice of layout. No W, classifier or reference scores."""
from functools import cache
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, roots_hermitenorm

from refine import grid

SEEDS = range(2152000,2152064)
DEPTHS = 2**np.arange(9)


@cache
def close(delta):
    # Integrate over M (resp. S), excluding the case where all other eligible values are lower by delta.
    v,w = roots_hermitenorm(180)
    w /= np.sqrt(2*np.pi)
    c = ndtr(v-delta)
    return 1-10*(w @ c**9), 1-90*(w @ (ndtr(-v)*c**8))


def discrepancy(n, seed):
    x,idx,w,sp,coef,hi = grid(n,seed)
    i,j,k = idx.T
    r = np.arange(len(k))
    a,b,u = x[r,i], x[r,j], x[r,k]
    cdf = ndtr(-u)-ndtr(-hi)
    v,d,z = sp.T
    pair = 10*idx[:,[0,0,2]]+idx[:,[1,2,0]]
    label = pair%10
    valid = (np.arange(100)//10 != np.arange(100)%10)
    def score(p,mass):
        m = np.bincount(pair.ravel(),weights=(coef*mass).ravel(),minlength=100)
        mm = m.reshape(10,10)
        e = (m[valid]-p/90)**2
        return np.array([(m.sum()-p)**2,
                         ((mm.sum(0)-p/10)**2).sum(),
                         ((mm.sum(1)-p/10)**2).sum(),e.sum()])*len(k)/p

    out=[]
    for delta in (.05,.2,.5):
        upper,lower=close(delta)
        same = a-b <= delta
        before = (ndtr(a)-ndtr(a-delta))/cdf
        after = (ndtr(a+delta)-ndtr(a))/cdf
        prev = (ndtr(b)-ndtr(b-delta))/cdf
        nxt = (ndtr(b+delta)-ndtr(b))/cdf
        out.extend([score(upper,np.column_stack([v*same,np.minimum(d,before),np.minimum(z,after)])),
                    score(lower,np.column_stack([np.minimum(v,prev),np.minimum(d,nxt),z*same]))])
    # Exact probability of at most one or at most two positive inputs.
    g=(.5-ndtr(u))/cdf
    out.extend([score(11/1024,np.column_stack([v*(b<0),np.clip(g-v,0,d),z*(a<0)])),
                score(56/1024,np.column_stack([np.clip(g,0,v),d*(b<0),z*(b<0)]))])
    return np.array(out)


def selection(seeds):
    raw=np.array([[discrepancy(int(n),s) for n in DEPTHS] for s in seeds])
    # Give each stratum and gap its own normalization using only the designs.
    norm=raw/(raw.mean(0)+1.e-15)
    quality=norm.mean((2,3))
    criterion=quality.mean(1)+.2*quality.max(1)
    order=criterion.argsort()
    print("True marginal Gaussian near-tie masses",[(d,close(d)) for d in (.05,.2,.5)])
    print("Designs",seeds,"dimensions",raw.shape,"order",np.array(seeds)[order])
    for h in order[:5]:
        print(seeds[h],round(criterion[h],5),"per-budget",quality[h].round(3))
    print("CPU",process_time())
    return seeds[order[0]]


if __name__=='__main__':
    print("Selected",selection(SEEDS[:int(sys.argv[1])] if len(sys.argv)>1 else SEEDS))
