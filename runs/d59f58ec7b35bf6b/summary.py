"""Per-start endpoints, deterministic pointwise paired intervals and complete prediction ledger."""
from math import sqrt
from statistics import NormalDist

import numpy as np

from cube import Y, logits

PASS = {}
RAW = {}


def diff(a, b):
    return a.astype(float)-b


def hit(a,b):
    return .5+.5*np.sign(diff(a,b))


def cos(x,y):
    d = np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),d,out=np.zeros_like(d),where=d!=0)


def codes(z):
    return z.argmax(-1).astype('i1')


def mask(x):
    return np.packbits(x,axis=-1,bitorder='little')


def metrics(w, teacher, z=None):
    z = logits(w) if z is None else z
    tag = {'P':0,'Q':1,'N':2}[teacher]
    y = Y[tag]
    sign = 1-y
    gap = z[...,0]-z[...,2]
    own = z[...,np.arange(16),y]
    sg = sign*gap
    margin = np.minimum(sg,own-z[...,1])
    ok = margin>0
    g = gap.reshape(*gap.shape[:-1],4,4)
    s = sign.reshape(4,4)
    direction = (g[...,2:]-g[...,1::-1])*s[:,2:]>0
    f = ok.reshape(*ok.shape[:-1],4,4)
    ce = np.logaddexp.reduce(z,axis=-1)-own
    other = {'acc':ok.mean(-1),'S':ok.all(-1),'low':f[...,1:3].all((-1,-2)),
             'high':f[...,(0,3)].all((-1,-2)), 'prefix':f.all(-1).mean(-1),
             'partner':(sg>0).all(-1),'third':((sg>0)&(own<=z[...,1])).mean(-1),
             'ties':(margin==0).mean(-1), 'min':margin.min(-1), 'T':sg.mean(-1), 'CE':ce.mean(-1)}
    if tag != 2:
        other.update(flips=direction.mean((-1,-2)),allFlips=direction.all((-1,-2)),
                     slopes=(np.diff(g,axis=-1)*s[:,1:]>0).all((-1,-2)))
    return other


def wilson(p,n):
    z = NormalDist().inv_cdf(.975)
    k = z*z/n
    return (p+k/2+np.array([-1.,1.])*sqrt(k*(p*(1-p)+k/4)))/(1+k)


def bootstrap(x, seed, draws=20000):
    """Repeat each whole start, keeping paired outcomes together. Chunk for memory."""
    rng = np.random.default_rng(seed)
    n,d = x.shape
    result = np.empty((draws,d))
    block = max(16,min(2048,1000000//n))
    for i in range(0,draws,block):
        count = min(draws-i,block)
        ids = rng.integers(0,n,(count,n))
        ids += n*np.arange(count)[:,None]
        weight = np.bincount(ids.ravel(),minlength=n*count).reshape(count,n)
        result[i:i+count] = weight@x/n
    return np.quantile(result,[.025,.975],axis=0).T


def report(tag, values, tests=None, seed=1997000):
    tests = tests or {}
    print(tag, '  mean        95% lower upper   n')
    floats = [k for k,x in values.items() if len(x) and x.dtype!=bool and np.isfinite(x).all()]
    ci = {}
    if floats:
        matrix = np.column_stack([values[k] for k in floats]).astype(float)
        ci = dict(zip(floats,bootstrap(matrix,seed)))
    for k,x in values.items():
        assert x.ndim==1, (tag,k,x.shape)
        n = len(x)
        if n and np.isfinite(x).all():
            score = x.mean()
            l,h = wilson(score,n) if x.dtype==bool else ci[k]
        else:
            score = l = h = np.nan
        extra = ''
        if k in tests:
            op,t = tests[k]
            passed = bool(l>t if op=='>' else h<t)
            extra = f"   {op}{t} {'pass' if passed else 'miss'}"
            PASS[tag+'/'+k] = passed
        print(f"  {k:26} {score:11.7f} {l:11.7f} {h:11.7f} {n:6}"+extra)
    assert not (tests.keys()-values.keys())


def table(name, rows, fields):
    print(name, 'n', *fields)
    for k,v in rows.items():
        print(k,len(v[fields[0]]), *(f"{v[f].mean():.6g}" for f in fields))


def verdict():
    print('Gates passed',sum(PASS.values()),'of',len(PASS))
    print('Misses',*[k for k,v in PASS.items() if not v])
