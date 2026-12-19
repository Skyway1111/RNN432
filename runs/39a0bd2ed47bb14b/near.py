"""Conditional open-gate opportunities versus signed gradients at the cut."""
from common import *
from force import fields,design
from scipy.special import ndtr
import sys

N = 4096
TRIAL = design(N,1711010)
# Effect directions are signed inhibition: a more negative edge on arm a gives positive a-b.
OPP = 'open jac jac2 empirical smallUse bigUse smallOnly bigOnly grad signed standardized SNR edge excess activeShift'.split()
DIRECT = ['NR','SR','ZA','NC','BR','LM','HG','NB']
OPTIONS = ['approx','mean','norm','debiased','marginal']


def opportunity(state,ix,x,inc):
    w,m,v = state.astype(float)
    j,I = int(ix[0]),ix[1:4]
    a,r,o = unpack(w)
    h,u,_ = fields(w,x)
    b = h@r[I].T
    on = b+x[:,1:,None]*a[I]>0
    ratio = np.divide(b,abs(a[I]),out=np.zeros_like(b),where=a[I]!=0)
    p = np.where(a[I]==0,(b>0).astype(float),ndtr(ratio))
    h_j = h[:,:,j:j+1]
    gate = (h_j>0).astype(float)
    rec = (inc>0)[...,None]
    prev = np.maximum.accumulate(np.column_stack([np.zeros(len(x)),x[:,:8]]),1)
    small = rec & ((ndtr(-x[:,:9])>=.5*ndtr(-prev))[...,None])
    big = rec & ~small
    s = (small.astype(float)-big)
    assert np.array_equal(s!=0,rec)
    # Conditional exact Gate, Jacobian, and squared Jacobian of the *immediate* state.
    def sign(z):
        return (z*s).sum((0,1))/(z*rec).sum((0,1)).clip(min=1.e-30)
    def aggregate(z):
        return z.sum((0,1))/len(x)
    g = u[:,:,I]*h_j
    raw = g.sum(1)
    sig = np.sqrt(aggregate(g*g)+1e-30)/32
    use1 = aggregate(g*small)
    use2 = aggregate(g*big)
    rms = np.sqrt(np.mean(h*h,axis=(0,1)))
    extra = np.column_stack((sign(gate*p),sign(h_j*p),sign(h_j**2*p),sign(gate*on),use1,use2,
                             aggregate(gate*p*small),aggregate(gate*p*big),use1-use2,
                             sign(abs(g)),(use1-use2)/sig,aggregate(g*rec)/sig,
                             -r[I,j]*rms[j]/rms[I].clip(min=1e-30),np.repeat(sign(h_j),3),
                             np.repeat(sign(gate),3)))
    assert extra.shape==(3,len(OPP))
    # Native and masked per-use gradients, including exactly matched disjoint random deletions.
    d = dict(N=np.zeros_like(rec),R=rec,S=rec[np.arange(len(x))^1],C=~rec,B=np.ones_like(rec),A=small,Z=big,
             M=rec&np.isin(np.arange(9),np.arange(1,8))[None,:,None],L=rec&(np.arange(9)==8)[None,:,None])
    ids = 16+16*I+j
    old,vel = m[ids],v[ids]
    def update(g):
        return RATES[8192]*(.9*old+.1*g)/((.999*vel+.001*g*g)**.5+1.e-8)
    vals,shots = {},{}
    for k,mask in d.items():
        terms = g*(~mask)
        vals[k] = aggregate(terms)
        shots[k] = terms.sum(1).reshape(-1,1024,3).mean(1)
    for arm,donor in [('G','R'),('H','S')]:
        for obj in (vals,shots):
            obj[arm] = np.where(obj['N']*obj[donor]<0,-obj['N'],obj['N'])
    preds = []
    for c1,c2 in DIRECT:
        ga,gb = vals[c1],vals[c2]
        preds.append([update(ga)-update(gb),
                      ga-gb, (ga-gb)/sig, .1*RATES[8192]*(ga-gb)/(np.sqrt(vel)+1.e-8),
                      (update(shots[c1])-update(shots[c2])).mean(0)])
    return extra,np.array(preds)


def audit():
    from risk import site,change
    w,w0 = zoo(2,8192),zoo(2,4096)
    ix = site(w,w0)[0]
    rng = np.random.default_rng(PILOT+91)
    s = np.stack((w,w*0,w*0))
    x,t = opportunity(s,ix,*TRIAL)
    p = rng.permutation(16)
    a = 2.**rng.uniform(-4,4,16)
    ss = np.stack([change(z,a,p) for z in s])
    z,_ = opportunity(ss,np.argsort(p)[ix],*TRIAL)
    np.testing.assert_allclose(x[:,[0,1,2,3,6,7,9,10,11,12,13,14]],z[:,[0,1,2,3,6,7,9,10,11,12,13,14]],atol=1e-11)
    # Independent truncated-normal median identity and symmetric first step.
    from scipy.special import ndtri
    cut = np.arange(0,6,.05)
    half = -ndtri(.5*ndtr(-cut))
    np.testing.assert_allclose(ndtr(-half),ndtr(-cut)/2,rtol=3e-14)
    print('s2, invariant opportunity ratios and half-tail identity pass')
    print(ix)
    print(OPP)
    print(x)


def freeze():
    with np.load(CACHE/'pred.npz') as z:
        ix = z['sites']
    pieces = []
    for first in range(F,F+len(ix),64):
        with np.load(CACHE/f'prefix_{first}.npz') as z:
            for state,loc in zip(z['state'][:,0],ix[first-F:first-F+64]):
                pieces.append(opportunity(state,loc,*TRIAL))
    aux,direct = map(np.stack,zip(*pieces))
    assert np.isfinite(aux).all() and np.isfinite(direct).all()
    print('extra forecasts',aux.shape,direct.shape,digest(aux,direct))
    print(OPP,'forecast means',aux.mean((0,1)))
    print(DIRECT,OPTIONS,'means',direct.mean((0,3)))
    np.savez(CACHE/'near.npz',aux=aux,direct=direct)


if __name__=='__main__':
    audit() if sys.argv[1]=='check' else freeze()
