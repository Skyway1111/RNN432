"""Integrate Gaussian decisions, keeping tied regions distinct from either strict result."""
from functools import lru_cache
import numpy as np

from az import tiny
from common import support, rng
from experiments.tiny_sectors import sectors


@lru_cache(maxsize=2)
def bootstrap(n):
    gen = rng(1940000,90)
    w = np.empty((20000,n))
    for i in range(0,len(w),200):
        idx = gen.integers(n,size=(200,n))+n*np.arange(200)[:,None]
        w[i:i+200] = np.bincount(idx.ravel(),minlength=200*n).reshape(200,n)/n
    return w


def interval(sample):
    return np.quantile(sample,[.025,.975],axis=0)


def stat(label, data, denom=None, unit=1., precision=6):
    x = np.asarray(data,float)
    assert x.ndim==1 and np.isfinite(x).all()
    if len(x)==0:
        print(label,'empty')
        return np.full(3,np.nan)
    if denom is None:
        point = x.mean()
        sample = bootstrap(len(x))@x
    else:
        y = np.asarray(denom,float)
        if y.sum()==0:
            print(label,"undefined, zero total denominator",len(y))
            return np.full(3,np.nan)
        point = x.sum()/y.sum()
        a,b = (bootstrap(len(x))@np.column_stack([x,y])).T
        sample = a[b!=0]/b[b!=0]
        if len(sample)!=20000:
            print('zero-denominator resamples',20000-len(sample))
    q = np.r_[point,interval(sample)]*unit
    p,l,h = [f'{v:.{precision}f}' for v in q]
    print(f'{label:<47} {p} [{l}, {h}] n={len(x)}')
    return q


def gates(w):
    """First coactivation, final activation by unit, and final coactivation."""
    a,R,_ = tiny.unpack(w)
    mass = np.zeros(3)
    for s in (-1,1):
        base = R@np.maximum(0,s*a)
        lo = np.full(2,-np.pi/2)
        hi = -lo
        for j in (0,1):
            if a[j]==0:
                if base[j]<=0:
                    hi[j] = lo[j]
            elif a[j]>0:
                lo[j] = np.arctan(-base[j]/a[j])
            else:
                hi[j] = np.arctan(-base[j]/a[j])
        mass[:2] += hi-lo
        mass[2] += max(0.,hi.min()-lo.max())
    return np.r_[.5*(a[0]*a[1]>0),mass/(2*np.pi)]


LABELS = ('side tie acc acc1 strict0 strict1 wrongstrict sameinput opposedD '
          'overlap1 active0 active1 overlap2').split()


def decision(w):
    m,s,y = map(np.array,zip(*sectors(tiny.unpack(w))))
    side = int(np.any(s<0))-int(np.any(s>0)) if s.any() else 2
    assert side==support(w) and abs(m[y==0].sum()-.5)<1.e-12 and abs(m[y==1].sum()-.5)<1.e-12
    v = np.cumsum(m)
    v[-1] = 1.
    exact = (v,s,y)
    acc = m@((s>0)==y)
    acc1 = m@((s>=0)==y)
    strict = np.array([m@((s<0)&(y==0)),m@((s>0)&(y==1))])
    d = w[8:]-w[6:8]
    row = np.r_[side,m@(s==0),acc,acc1,strict,1-strict.sum()-m@(s==0),
                w[0]*w[1]>0,d[0]*d[1]<0,gates(w)]
    return row,exact


def joint(left,right):
    a,s,y = left
    b,t,z = right
    edges = np.union1d(a,b)
    mass = np.diff(np.r_[0.,edges])
    c = edges-mass/2
    i = np.searchsorted(a,c)
    j = np.searchsorted(b,c)
    assert mass[y[i]!=z[j]].sum()<1.e-12
    code = y[i]*9+(s[i]+1)*3+t[j]+1
    return np.bincount(code,weights=mass,minlength=18).reshape(2,3,3)


def analyze(w, pairs):
    stats,changes = [], []
    for row in w:
        values,parts = zip(*(decision(x) for x in row))
        stats.append(np.stack(values))
        changes.append(np.stack([joint(parts[i],parts[j]) for i,j in pairs]))
    stats,changes = np.stack(stats),np.stack(changes)
    z = {k:v for k,v in zip(LABELS,stats.transpose(2,0,1))}
    z.update(both=z['side']==0,useful=np.minimum(z['strict0'],z['strict1'])>.1,
             strict=z['strict0']+z['strict1'],both_active=np.minimum(z['active0'],z['active1'])>0)
    z['same_both'] = z['both'] & (z['sameinput']>0)
    return z,changes


def columns(z,names):
    print('name n sole0 sole1 both alltie common-input-both opposite-input-sole useful '
          'both-hidden-active strict0 strict1 wrongstrict tie acc0 acc1 coactive-first coactive-last')
    for i,name in enumerate(names):
        counts = np.array([(z['side'][:,i]==c).sum() for c in (1,-1,0,2)])
        sole = (~z['both'][:,i]) & (z['sameinput'][:,i]==0)
        val = [z[k][:,i].mean() for k in ('strict0','strict1','wrongstrict','tie','acc','acc1','overlap1','overlap2')]
        print(name,len(sole),*counts,z['same_both'][:,i].sum(),sole.sum(),z['useful'][:,i].sum(),
              z['both_active'][:,i].sum(),*['%.7f'%x for x in val])


def changes(label,q):
    print(label,'first arm by second, strict0/tie/strict1\n',q.mean(0).sum(0))
    label,i,j = np.indices((2,3,3))
    opposite = abs(i-j)==2
    changed = (i==2)!=(j==2)
    better = ((i==2)==label).astype(int)-((j==2)==label).astype(int)
    mass = lambda mask:(q*mask).sum((1,2,3))
    stat('different hard answers',mass(changed))
    stat('opposite strict answers',mass(opposite),precision=9)
    stat('strict share of changed answers',mass(opposite),mass(changed))
    print('accuracy gain from strictly opposite / first tied / second tied',
          *[round(float(mass(better*mask).mean()),8) for mask in [opposite,i==1,j==1]])
