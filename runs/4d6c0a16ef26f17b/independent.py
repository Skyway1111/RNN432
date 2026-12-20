"""Independent dense array rules and an exact small coverage check."""
import math
from itertools import combinations
import numpy as np
from scipy.special import ndtr
from design import unpack,pulse,drives,threshold,variants,forecast,inputs,EARLY,METHODS
from validate import intervals

Q = 2**50


def rules(w,d,x,precise=True):
    a,r,o = unpack(w)
    t = -d/a
    p = ndtr(t)
    if precise:
        q = np.fromiter((int(math.erfc(-v*math.sqrt(.5))*.5*Q+.5) for v in t.ravel()),
                        dtype=np.int64,count=t.size).reshape(t.shape)
    else:
        q = np.rint(p*Q).astype(np.int64)
    zero = np.zeros((len(d),1),np.int64)
    ids = np.arange(len(x))
    costs = []
    for c in q.T:
        y = np.minimum.reduce([q,Q-q,abs(q-c[:,None])])
        lo,hi = np.where(q<c[:,None],y,0),np.where(q>c[:,None],y,0)
        costs.append(np.sort(lo,1)[:,:-2].sum(1)+np.sort(hi,1)[:,:-2].sum(1))
    raw = d+x[:,None]*a
    results = []
    for cut in (np.argmin(costs,axis=0),np.full(len(x),pulse(w)[0])):
        v,pr = q[ids,cut,None],p[ids,cut,None]
        side = x>t[ids,cut]
        union = np.zeros(len(d))
        mismatch = np.zeros(len(d),bool)
        guess = np.zeros_like(mismatch,dtype=np.int32)
        for i,l,h,L,H in ((0,zero,v,zero,pr),(1,v,Q+zero,pr,1+zero)):
            imp = np.minimum(q-l,h-q).clip(min=0)
            keep = np.argsort(-imp,axis=1,kind='stable')[:,:2]
            live = np.zeros_like(p,dtype=bool)
            np.put_along_axis(live,keep,True,axis=1)
            upper = 2*q < l+h
            on = upper==(a>0)
            choose = np.where(live,raw>0,on)
            rows = side==i
            guess[rows] = ((choose*raw)@o.T).argmax(1)[rows]
            mismatch[rows]=(choose!=(raw>0)).any(1)[rows]
            # Directly inspect all possible Gaussian sign patterns, including zero-length gaps.
            ends = np.sort(np.column_stack((L,H,np.clip(p,L,H))),axis=1)
            for j in range(17):
                gap = ends[:,j+1]-ends[:,j]
                above = p<=ends[:,j,None]
                union += gap*np.any((above!=upper)&~live,axis=1)
        results.append((guess,mismatch,union))
    return results


def verify_coverage(w,d,x,s):
    q = ndtr(-d/w[:16])
    edges = np.sort(np.column_stack((np.zeros(len(x)),q,np.ones(len(x)))),1)
    for col,b in enumerate([1,2,3,6],start=9):
        u = 6//b
        v = edges[:,u:]-edges[:,:-u]
        starts = [c for c in combinations(range(v.shape[1]),b)
                  if all(h-l>=u for l,h in zip(c,c[1:]))]
        cover = np.array([v[:,z].sum(1) for z in starts]).max(0)
        np.testing.assert_allclose((1-cover).sum(),s[4*col+1],atol=5.e-11)


def exact_toy():
    # Pure integer masses, enumerate all legal live sets and neighboring cuts,
    # no median assumption. For a chosen live set, best mask = most probable frozen vector.
    g = np.random.default_rng(5649103)
    for B,k in [(2,2),(3,1)]:
        for n in [6,7,8]:
            for _ in range(20):
                p = g.integers(1,1000,n+1)
                def best(l,h):
                    val = 0
                    for live in combinations(range(n),k):
                        bucket = {}
                        for j in range(l,h):
                            y = tuple(int(j>i) for i in range(n) if i not in live)
                            bucket[y]=bucket.get(y,0)+p[j]
                        val=max(val,max(bucket.values()))
                    return val
                f = {(l,h):best(l,h) for l in range(n+1) for h in range(l+1,n+2)}
                truth = max(sum(f[i,j] for i,j in zip((0,*c),(*c,n+1)))
                            for c in combinations(range(1,n+1),B-1))
                packing = max(sum(p[i:i+k+1].sum() for i in c)
                              for c in combinations(range(n-k+1),B)
                              if all(j-i>k for i,j in zip(c,c[1:])))
                assert truth==packing
    print('120 exact small integer mask optima vs exhaustive packing passed')


if __name__=='__main__':
    exact_toy()
    g = np.random.default_rng(5649101)
    w = g.normal(size=432)*.21
    x = g.normal(size=(256,10))
    f = forecast(w,901,x)
    d=drives(w,x)[1]
    edits,_=threshold(w,d)
    for i,v in enumerate(variants(w,901)):
        b=edits[i-2] if i in (2,3) else drives(v,x)[1]
        for col,(y,bad,union) in enumerate(rules(v,b,x[:,-1])):
            np.testing.assert_array_equal(y,f[0][i,:,col])
            np.testing.assert_allclose(union.sum(),f[1][i,4*col+1],atol=1.e-10)
            np.testing.assert_equal(bad.sum(),f[1][i,4*col+3])
        verify_coverage(v,b,x,f[1][i])
        z=intervals(v,x,b,9)
        np.testing.assert_array_equal(z[:,11],f[0][i,:,0])
    print('Disjoint synthetic all 6 arms, NumPy branch rules, all sign patterns, disjoint-window enumerations passed')
