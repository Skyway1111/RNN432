"""Natural subgroups, lower-value swaps, reversal families, and a capping intervention."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri
from data import CACHE, END, choices, digest, normal, weights
from fit import ARCHIVE, predict
from stats import header, ratio, row

RULES = ('P','T','S','W','Wide','U')
N = 65536


def rates(name, keys, xs):
    print(name, *(' '.join((k, x.show())) for k,x in zip(keys, xs)))


def summary(label, y, ans, ps, valid):
    print('slice', label, 'n/netWrong', int(np.broadcast_to(valid, y.shape).sum()),
          int((valid & (y!=ans)).sum()))
    for k, p in ps.items():
        row(label+' '+k, y, ans, p, valid)


def natural(x, y, a, p):
    rows = np.arange(len(x))
    order = x.argsort(1)[:, ::-1]
    m,s,t = (x[rows,i] for i in order[:, :3].T)
    assert np.array_equal(a, order[:,1])
    gap = np.minimum(m-s,s-t)
    for label, valid in (('near.1',gap<.1), ('far.1',gap>=.1), ('far.25',gap>=.25),
                         ('two-positive',s>0), ('zero-or-one-positive',s<=0)):
        summary(label, y, a, p, valid)
    rank = np.argsort(order,1)[rows,y]+1
    for r in (1, 3, 4):
        valid = rank==r if r<4 else rank>=4
        print('teacher wrong rank', r, 'or worse' if r==4 else 'exact', 'n', valid.sum())
        for k, pred in p.items():
            chosen = np.argsort(order,1)[rows,pred]+1
            v = chosen==r if r<4 else chosen>=4
            exact = (pred==y) & valid
            rates(f'rank {r} {k}', ('R','Q','wrongMass'),
                  (ratio(exact,valid),ratio(exact,v),ratio(v)))
    # An arbitrary interval of task coefficients yields a precision-recall curve.
    for k in ('P','T','S'):
        from learn import pin
        base = pin(x)
        z = np.stack([predict('main',name,END,k,x) for name in ARCHIVE])
        for shift in (-15,-10,-5,0,5,10,20,40,80):
            pred = (z+shift*base).argmax(-1)
            if not shift:
                assert np.array_equal(pred, p[k])
            row(f'fixed_shift {k} {shift}', y, a, pred)


def resample(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,10))
    z = x.copy()
    low, top = np.split(x.argsort(1), [7], axis=1)
    lim = ndtr(np.take_along_axis(x, top[:,:1], axis=1))
    np.put_along_axis(z, low, ndtri(rng.random(low.shape)*lim), axis=1)
    assert np.array_equal(z.argsort(1)[:,7:], top)
    return np.stack([x, z]), np.broadcast_to(top[:,1], (2,n)), np.ones(n)


def reversal(n, seed, k):
    rng = np.random.default_rng(seed)
    prefix = rng.standard_normal((n,k))
    r = np.arange(n)
    b,a = prefix.argsort(1)[:, -2:].T
    m,s = ndtr(prefix[r,a]), ndtr(prefix[r,b])
    flip = prefix.copy()
    flip[r,a],flip[r,b] = prefix[r,b],prefix[r,a]
    u = 10-k
    hi = rng.random((n,u))*m[:,None]
    hi[r,rng.integers(u,size=n)] = rng.uniform(m,1)
    lo = rng.random((n,u))*s[:,None]
    x = np.stack([np.column_stack([v,ndtri(z)]) for v in (prefix,flip) for z in (hi,lo)])
    ans = np.stack([a,b,b,a])
    assert np.array_equal(x.argsort(2)[:,:, -2],ans)
    mass = np.minimum(u*(1-m)*m**(u-1),s**u)
    return x, ans, mass


def family(kind, seed, x, ans, w):
    v = x.reshape(-1,10)
    shp = ans.shape
    ps = {m:np.stack([predict('main',name,END,m,v).argmax(-1).reshape(shp)
                      for name in ARCHIVE]) for m in RULES}
    y = np.stack([choices(weights(name),v).reshape(shp) for name in ARCHIVE])
    print('family', kind, 'PCG64', seed, 'clusters', len(w), 'inputsha',digest(v),
          'mean weight',w.mean(),'ESS',w.sum()**2/(w@w))
    ps['sort'] = np.broadcast_to(ans,y.shape)
    use = (y!=ans).any(1)
    changed = y[:,0]!=y[:,1]
    rates(kind, ('teacherAnyWrong','teacherChange01'), (ratio(use,w=w), ratio(changed,w=w)))
    r = {}
    for m, p in ps.items():
        hit = (p==y).all(1)
        task = (p==ans).all(1)
        row(kind+' '+m, y, ans, p, w)
        r[m] = [ratio(hit,w=w),ratio(hit&use,use,w=w),ratio(task,w=w)]
        if len(x)==2:
            ch = p[:,0]!=p[:,1]
            r[m] += [ratio(ch,w=w),ratio(hit&changed,changed,w),ratio(hit&changed,ch,w)]
        rates(kind+' '+m, ('allMatch','allGivenError','allTask','changes','exactChangeR','exactChangeQ'),r[m])
    for a,b in (('T','P'),('S','P'),('P','sort'),('S','W')):
        rates(kind+' '+a+'-'+b, ('allMatch','allGivenError','allTask','changes','exactChangeR','exactChangeQ'),
              [aa-bb for aa,bb in zip(r[a],r[b])])


def clipping(x,y,a,p):
    """Hold the sparse rule and fitted coefficients fixed. Flip the cap at scoring."""
    out = {}
    for before, after in (('W','S'), ('S','W')):
        zs = []
        for name in ARCHIVE:
            orig = predict('main', name, END, before, x)
            edit = predict('main', name, END, before, x, after)-orig
            edit -= edit.mean(1, keepdims=True)
            zs.append([orig.argmax(1), (orig+edit).argmax(1), (orig-edit).argmax(1),
                       (orig+np.roll(edit, 1, axis=1)).argmax(1)])
        pred = np.stack(zs)
        assert np.array_equal(pred[:,0],p[before])
        for i, desc in enumerate(('original','swap','mirror','roll1')):
            pp = pred[:,i]
            key = before+'to'+after+' '+desc
            out[key] = row(key,y,a,pp,keep=True)
            rates(key, ('flip','gain','lost','identifiedError'),
                  (ratio(pp!=p[before]), ratio((pp==y)&(pp!=p[before])),
                   ratio((pp!=y)&(p[before]==y)),ratio((pp==y)&(pp!=p[before])&(pp!=a))))
        for other in ('original','mirror','roll1'):
            key = before+'to'+after+' '
            rates(key+'swap-'+other, ('A','R','Q'),
                  [out[key+'swap'][k]-out[key+other][k] for k in ('A','R','Q')])


def run(stage):
    header()
    if stage=='dev':
        for k in (7,9):
            v,ans,w = reversal(256,1779950+k,k)
            print('dev cut',k,'mass',w.mean(),'n',len(v[0]))
        x,ans,_ = resample(4096,1779960)
        print('dev same-three',x.mean(),x.std(), 'input unchanged',np.mean(x[0]==x[1]))
    elif stage=='families':
        family('low7',1767020,*resample(32768,1767020))
        for k in (7,9):
            family(f'cut{k}',1768000+k,*reversal(16384,1768000+k,k))
    elif stage=='archive':
        x = np.vstack([normal(s,N) for s in (1767000,1767001)])
        with np.load(CACHE/f'test-{END}.npz') as t:
            y,a,p = t['y'],t['answer'],{k:t[k] for k in RULES}
        natural(x,y,a,p)
        clipping(x,y,a,p)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    st = process_time()
    run(sys.argv[1])
    print('diagnosticCPU',round(process_time()-st,3))
