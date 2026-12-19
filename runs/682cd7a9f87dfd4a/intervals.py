"""Integrate the last-input winning regions exactly, conditional on each sampled prefix."""
import sys
from time import monotonic

import numpy as np
from scipy.special import ndtr, ndtri

from analytic import challenge,stats
from spec import *

METRICS = 'before after gain loss gainClosing gainOpen gainOther openBefore openAfter off9 wrongOff9 vetoLowest'.split()
ROUTES = (('U','N'),('V','A'),('A','V'),('N','U'),('CEh','N'))


def winners(slopes,intercepts,cls,lo,hi):
    """Class cls must beat all nine affine rivals on this interval."""
    dm = slopes[:,cls,None]-slopes
    db = intercepts[:,cls,None]-intercepts
    db[:,cls] = 1.
    roots = np.divide(-db,dm,out=np.zeros_like(dm),where=dm!=0)
    low = np.maximum(lo,np.max(np.where(dm>0,roots,-np.inf),axis=1))
    high = np.minimum(hi,np.min(np.where(dm<0,roots,np.inf),axis=1))
    high[((dm==0)&(db<=0)).any(1)] = -np.inf
    return low,high


def integrate(w,donor,j,x,swap):
    """H: M8<x10<x9. Swap: x9<x10. Prefix law already conditioned on that ordering."""
    a,r,o = unpack(w)
    h = cond(w,x[:,:9])
    c = h@r.T
    delta = (unpack(donor)[1][j,j]-r[j,j])*h[:,j]
    x9 = x[:,8]
    bottom = x9 if swap else x[:,:8].max(1)
    top = np.full_like(x9,np.inf) if swap else x9
    norm = ndtr(-bottom)-ndtr(-top)
    assert (norm>0).all()
    roots = np.divide(-c,a,out=np.full_like(c,np.inf),where=a!=0)
    new = -(c[:,j]+delta)/a[j] if a[j] else np.full_like(x9,np.inf)
    cuts = np.sort(np.column_stack((roots,new,bottom,top)).clip(bottom[:,None],top[:,None]),axis=1)
    row,seg = np.where(np.diff(cuts,axis=1)>0)
    lo,hi = cuts[row,seg],cuts[row,seg+1]
    sample = np.where(np.isfinite(hi),.5*(lo+hi),lo+1.)
    def score(shift):
        const = c[row]
        const[:,j]+=shift*delta[row]
        gate = sample[:,None]*a+const>0
        l,b = winners((gate*a)@o.T,(gate*const)@o.T,8 if swap else 9,lo,hi)
        return l,b,gate[:,j]
    def mass(l,b):
        return (ndtr(-l)-ndtr(-b)).clip(min=0)/norm[row]
    l0,b0,on0 = score(0.)
    l1,b1,on1 = score(1.)
    prior,post = mass(l0,b0),mass(l1,b1)
    both = mass(np.maximum(l0,l1),np.minimum(b0,b1))
    gain,loss = post-both,prior-both
    full = mass(lo,hi)
    closed = h[row,j]<=0
    veto = o[9,j]<o[:9,j].min()
    if veto and not swap and unpack(donor)[1][j,j]<=r[j,j]:
        assert loss.max()<1e-10,loss.max()
    values = np.array([prior,post,gain,loss,gain*on0*~on1,gain*on0*on1,gain*~on0,
                       full*on0,full*on1,full*closed,(full-prior)*closed,full*veto])
    return values.sum(1)/len(x)


def test():
    z = np.load(CACHE/'dev0000.npz')
    rng = np.random.default_rng(DEV+300)
    x = challenge(rng.normal(size=(32,10)))
    errors = []
    K = 4096
    for b in range(2):
        j = z['sites'][b,0]
        for recipient,donor in ROUTES[:2]:
            w,d = [z['w'][b,ARMS.index(arm),-1] for arm in (recipient,donor)]
            for swap in (False,True):
                xs = x.copy()
                if swap:
                    xs[:,8:] = xs[:,[9,8]]
                pred = integrate(w,d,j,xs,swap)
                a,r,o = unpack(w)
                h = cond(w,xs[:,:9])
                bottom = xs[:,8] if swap else xs[:,:8].max(1)
                top = np.full_like(bottom,np.inf) if swap else xs[:,8]
                t = (np.arange(K)+.5)/K
                pts = ndtri(ndtr(bottom[:,None])*(1-t)+ndtr(top[:,None])*t)
                obs = []
                for Rjj in [r[j,j],unpack(d)[1][j,j]]:
                    rr = r.copy()
                    rr[j,j] = Rjj
                    logits = ((h@rr.T)[:,None]+pts[:,:,None]*a).clip(min=0)@o.T
                    truth = 8 if swap else 9
                    obs.append((logits[:,:,truth]>np.delete(logits,truth,2).max(2)))
                expected = [obs[0].mean(),obs[1].mean(),(~obs[0]&obs[1]).mean(),(obs[0]&~obs[1]).mean()]
                errors.append(np.max(np.abs(pred[:4]-expected)))
    print('piecewise winners vs dense midpoint quantiles. Max error',max(errors))
    assert max(errors)<.001
    probe = challenge(rng.normal(size=(512,10)))
    errs = []
    for i in range(8):
        w = z['w'][i,0,-1]
        d = z['w'][i,ARMS.index('U'),-1]
        j,k = z['sites'][i]
        p = rng.permutation(16)
        jp,kp = np.argsort(p)[[j,k]]
        f = np.exp2(rng.integers(-5,6,size=16))
        def transform(w):
            a,r,o = unpack(w)
            return np.r_[a[p]*f,(r[p][:,p]*f[:,None]/f).ravel(),(o[:,p]/f).ravel()]
        u,v = transform(w),transform(d)
        np.testing.assert_array_equal(p[select(u,probe)],select(w,probe))
        errs.append(abs(stats(w,probe[:,:9],j,k)[0]-stats(u,probe[:,:9],jp,kp)[0]).max())
        errs.append(abs(integrate(w,d,j,probe,False)-integrate(u,v,jp,probe,False)).max())
    print('selection, six by nine self terms and integrated transfer under random positive rescaling and permutation',
          max(errs))
    assert max(errs)<1e-10


def run(start,n):
    t = monotonic()
    x = challenge(np.random.default_rng(TEST+30).normal(size=(1024,10)))
    swap = x.copy()
    swap[:,8:] = swap[:,[9,8]]
    sites = np.load(HERE/'cut.npz')['sites'][start:start+n,0]
    weights = np.load(HERE/'active.npz')['w'][start:start+n]
    out = np.array([[[integrate(w[ARMS.index(a)],w[ARMS.index(b)],j,z,i) for i,z in enumerate((x,swap))]
                     for a,b in ROUTES] for w,j in zip(weights,sites)])
    print('intervals',start,n,out.shape,digest(out),'seconds',monotonic()-t)
    return out


if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    else:
        n = int(sys.argv[1])
        out = run(0,n)
        if n==512:
            np.save(HERE/'intervals.npy',out)
