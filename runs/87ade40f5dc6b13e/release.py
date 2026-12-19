"""Disjoint exploratory test. Is there a hidden reversal that a different readout can recover?"""
import resource
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri, ndtr

from az.field import unpack
from experiments.reversal import advance, cases, wins
from report import Pairs
from spec import A, CACHE, FIRST, HERE, TEST, TIMES, digest

STAGES = [(t,a) for t in (4096,8192,32768) for a in ('NKT' if t==4096 else 'NKTP')]
METHODS = ('native','hard','soft','subtract','sham')
FIELDS = 'R9 pair H L mid weighted secondH lastH otherH positiveI share acc ce'.split()
REG = 1e-5


def test_design(seed):
    def data(s,n):
        x = np.random.default_rng(s).normal(size=(n,10))
        return x,x.argsort(1)[:,-2]
    fit,truth = data(seed,16384)
    test,label = data(seed+1,32768)
    q = cases(9,1,seed+2,16384)
    h,l = q.mass
    m = 1-h-l
    assert np.all(m>0)
    mid = ndtri(l+m*np.random.default_rng(seed+3).random(len(m)))
    suffix = np.vstack((q.suffix[...,0],mid,ndtri(1-h/2),ndtri(l/2)))
    y = np.concatenate((q.target,np.full((2,1,len(m)),9)),1)
    weights = np.vstack((h,l,m))
    return fit,np.eye(10)[truth],test,label,q.prefix,suffix,y,weights


def fit_decoders(h,y):
    """In whitened coordinates the squared-logit penalty is ||b||²/2 times REG."""
    n = len(h)
    d = np.linalg.norm(h,axis=0)
    d[d==0] = 1
    u,s,v = np.linalg.svd(h/d,full_matrices=False)
    rank = (s>1e-12*s[0]).sum()
    design = np.ascontiguousarray(u[:,:rank])*np.sqrt(n)
    heads,logs = [],[]
    for a in (1.,A):
        target = (design.T@(a*y+.1*(1-a))/n).ravel()
        def obj(b):
            z = design@b.reshape(rank,10)
            maximum = z.max(1,keepdims=True)
            p = np.exp(z-maximum)
            denom = p.sum(1,keepdims=True)
            loss = (maximum+np.log(denom)).mean()-target@b+REG*(b@b)/2
            g = (design.T@(p/denom)/n).ravel()-target+REG*b
            return loss,g
        r = minimize(obj,np.zeros(rank*10),jac=True,method='L-BFGS-B',
                     options={'maxiter':500,'ftol':1e-12,'gtol':2e-7})
        norm = np.linalg.norm(r.jac)
        if norm>8e-6:
            print('Refine optimizer',a,r.nit,norm,r.message)
            r = minimize(obj,r.x,jac=True,method='BFGS',options={'maxiter':300,'gtol':2e-7})
            norm = np.linalg.norm(r.jac)
        wo = ((r.x.reshape(rank,10).T*np.sqrt(n)/s[:rank])@v[:rank])/d
        np.testing.assert_allclose(h@wo.T,design@r.x.reshape(rank,10),rtol=1e-7,atol=1e-7)
        heads.append(wo)
        logs.append([rank,float(r.success),r.nit,r.fun,norm,norm**2/(2*REG)])
    return heads,logs


def summarize(z,labels,mass):
    margin,ok = wins(z,labels)
    weights = mass[:2].min(0)
    weights /= weights.sum()
    pair = (margin[:,:2]>0).all((0,1))
    r = weights @ ok[:,:2].all((0,1))
    hit = (mass*ok.mean(0)).sum(1)
    conditional = hit/mass.sum(1)
    high = z[:,0].argmax(-1)
    def freq(buf):
        return (mass[0]@buf.mean(0))/mass[0].sum()
    second = freq(high==labels[::-1,0])
    last = freq(high==9)
    other = 1-freq(high==labels[:,0])-second-last
    interaction = margin[:,:2].sum((0,1))
    scale = abs(margin[:,:2]).sum((0,1))
    return np.array([r,weights@pair,*conditional,hit.sum()/len(weights),second,last,other,
                     weights@(interaction>1e-10*(1+scale)),(weights@interaction)/(weights@scale)])


def subtract(z,a,b,shift):
    edited = z.copy()
    rows = np.arange(len(a))
    edited[...,rows,a] -= shift/2
    edited[...,rows,b] += shift/2
    return edited


def bias(z,a,b):
    rows = np.arange(len(a))
    d = z[...,rows,a]-z[...,rows,b]
    return (d[0]-d[1]).mean(0)/2


def empirical(z,y):
    return np.array([(z.argmax(1)==y).mean(),(logsumexp(z,1)-z[np.arange(len(y)),y]).mean()])


def iid(w,x,label,heads):
    h = advance(w,np.zeros((len(x),16)),x[:,:9])
    y = np.maximum(h@w.Wh.T + x[:,9:]*w.Wi,0.)
    z = y@w.Wo.T
    rows = np.arange(len(x))
    b,a = x[:,:9].argsort(1)[:,-2:].T
    swap = x[:,:9].copy()
    swap[rows,a],swap[rows,b]=x[rows,b],x[rows,a]
    alt = advance(w,np.zeros_like(h),swap)
    medians = ndtri(np.stack((.5+.5*ndtr(x[rows,a]),.5*ndtr(x[rows,b]))))
    f = np.maximum((np.stack((h,alt))@w.Wh.T)[:,None] + medians[None,...,None]*w.Wi,0.)
    delta = bias(f@w.Wo.T,a,b)
    left = empirical(subtract(z,a,b,delta),label)
    right = empirical(subtract(z,a,b,-delta),label)
    return np.stack([empirical(z,label),*(empirical(y@wo.T,label) for wo in heads),
                     left,(left+right)/2])


def examine(w,panel):
    train,label,x,y,pre,suffix,targets,mass = panel
    h = advance(w,np.zeros((len(train),16)),train)
    heads,logs = fit_decoders(h,label)
    ordinary = iid(w,x,y,heads)
    hp = advance(w,np.zeros((*pre.shape[:2],16)),pre)
    f = advance(w,hp[:,None],suffix[None,...,None])
    z = f @ w.Wo.T
    a,b = targets[0,:2]
    delta = bias(z[:,-2:],a,b)
    raw = z[:,:3]
    stats = [summarize(raw,targets,mass)]
    stats.extend(summarize(f[:,:3]@wo.T,targets,mass) for wo in heads)
    s = np.array([1,-1])[:,None,None]
    edit = subtract(raw,a,b,s*delta)
    sham = [subtract(raw,a,b,sign*delta) for sign in (-1,1)]
    before = wins(raw,targets)[0][:,:2].sum((0,1))
    for logits in (edit,*sham):
        after = wins(logits,targets)[0][:,:2].sum((0,1))
        np.testing.assert_allclose(before,after,atol=1e-11)
    stats.append(summarize(edit,targets,mass))
    stats.append(np.mean([summarize(z1,targets,mass) for z1 in sham],0))
    return np.column_stack([np.stack(stats),ordinary]),np.array(logs)


def run(first,n,pilot=False):
    panel = test_design(TEST+50 if not pilot else 827940)
    start = time.monotonic()
    for seed in range(first,first+n):
        results,logs = [],[]
        with np.load(CACHE/f'train{seed}.npz') as train:
            for t,arm in STAGES:
                row = train[arm][TIMES.searchsorted(t)]
                vals,fit = examine(unpack(row.astype(float),16,10),panel)
                results.append(vals)
                logs.append(fit)
        x,fit = np.stack(results),np.stack(logs)
        assert np.isfinite(x).all() and np.isfinite(fit).all()
        if not pilot:
            np.savez(CACHE/f'extension{seed}.npz',results=x,fit=fit)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        print(f'extension {seed} hash={digest([x,fit])} wall={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s RSS={rss:.1f}MiB')
        assert rss<1800
        if pilot:
            print('Pilot max objective gap bound',fit[...,-1].max())


def pack():
    import re
    logs = '\n'.join(f.read_text() for f in CACHE.glob('extension*.log'))
    hashes = dict(re.findall(r'extension (\d+) hash=([a-f0-9]{64})',logs))
    seeds = np.arange(FIRST+16,FIRST+80)
    x,f = [],[]
    for seed in seeds:
        with np.load(CACHE/f'extension{seed}.npz') as raw:
            x.append(raw['results'])
            f.append(raw['fit'])
        assert digest([x[-1],f[-1]])==hashes[str(seed)]
    np.savez_compressed(HERE/'extension.npz',seeds=seeds,results=np.stack(x),fit=np.stack(f),
                        times=[t for t,_ in STAGES],arms=[a for _,a in STAGES],methods=METHODS,
                        fields=FIELDS,optimizer='rank success steps loss gradnorm gap_bound'.split())
    print('Every exploratory extension hash verified.')


def report():
    with np.load(HERE/'extension.npz') as raw:
        x,f = raw['results'],raw['fit']
    show = Pairs(len(x)).show
    def get(a,field,t=32768,method='native'):
        return x[:,STAGES.index((t,a)),METHODS.index(method),FIELDS.index(field)]
    def diff(a,b,field,t=32768,method='native'):
        return get(a,field,t,method)-get(b,field,t,method)
    def adjust(method,field):
        return get('K',field,method=method)-get('K',field)
    print('Further exploration on 828016..79, after inspection of 828000..15. Point thresholds, paired 95% intervals.')
    print('Fits',f.shape,'optimizer false flags',np.sum(f[...,1]==0),'min rank',f[...,0].min(),
          'max gradient norm',f[...,4].max(),'max objective gap upper bound',f[...,5].max())
    show('P-K H 32768',diff('P','K','H'),'>',.20)
    show('P-K L 32768',diff('P','K','L'),'<',.10)
    show('K-P second on H 32768',diff('K','P','secondH'),'>',.10)
    for a in 'KN':
        show(f'P-{a} R9 8192',diff('P',a,'R9',8192),'>',.06)
    show('K-N hard refit acc 4096',diff('K','N','acc',4096,'hard'),'>',.05)
    show('P-N hard refit acc 8192',diff('P','N','acc',8192,'hard'),'>',.05)
    show('K hard refit-native R9 32768',adjust('hard','R9'),'>',.03)
    show('P-K hard refit R9 32768',diff('P','K','R9',32768,'hard'),'>',.10)
    show('K subtract-native R9 32768',adjust('subtract','R9'),'>',.05)
    show('K subtract-sham R9 32768',adjust('subtract','R9')-adjust('sham','R9'),'>',.06)
    show('K subtract-native H 32768',adjust('subtract','H'),'>',.10)
    show('K subtract-native L 32768',adjust('subtract','L'),'<',-.07)
    show('K subtract-native weighted 32768',adjust('subtract','weighted'),'<',-.03)
    show('K subtract-native iid 32768',adjust('subtract','acc'))
    show('P native-K subtract R9 32768',get('P','R9')-get('K','R9',method='subtract'),'>',.10)
    print('stage arm method',*FIELDS)
    for j,(t,a) in enumerate(STAGES):
        for k,method in enumerate(METHODS):
            print(t,a,method,*(f'{v:.7f}' for v in x[:,j,k].mean(0)))


if __name__=='__main__':
    op = sys.argv[1]
    if op=='pack':
        pack()
    elif op=='report':
        report()
    elif op=='pilot':
        run(FIRST,1,True)
    else:
        run(*map(int,sys.argv[1:]))
