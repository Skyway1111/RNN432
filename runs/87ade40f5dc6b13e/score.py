"""FP64 scoring on fixed inputs, calibration draws disjoint from evaluation."""
import resource
import sys
import time
import numpy as np
from scipy.special import logsumexp, softmax

from az.field import unpack
from az.zoo import checkpoint
from experiments.common import order_stat_means
from experiments.reversal import advance, cases, measure, wins
from spec import A, CACHE, FORK, GRID, KEY, PILOT, STOP, TEST, TIMES, dates, digest

ORD = 'acc order flip ce mult tuned rms tie top third meanpy over neg wrongpart cosNK'.split()
QFIELDS = 'R pair H L positiveI I share'.split()
GATES = 'id Ii G Gabs crossing useful cut sham extra'.split()
FIELDS = ORD + [v+str(k) for k in (7,9) for v in QFIELDS] + GATES
JOIN = np.array([[1.,-1.],[-1.,1.]])[:,:,None,None]


def scale(z,y):
    """Minimize calibration CE on a positive interval by safeguarded Newton steps."""
    z = z-z[np.arange(len(z)),y,None]
    lo, hi = 1e-6, 1024.
    if z.mean() >= 0:
        return lo
    s = 1/max(.01,z.std())
    for _ in range(32):
        p = softmax(s*z,axis=1)
        d = np.einsum('ij,ij->i',p,z)
        g = d.mean()
        h = (np.einsum('ij,ij,ij->',p,z,z)-d@d)/len(d)
        if abs(g)<1e-10:
            break
        if g>0:
            hi = s
        else:
            lo = s
        u = s-g/max(h,1e-18)
        if not lo < u < hi:
            u = min(2*s,(lo+hi)/2)
        s = u
    return s


def ordinary(seed, n, template):
    x = np.random.default_rng(seed).normal(size=(n,10))
    rank = x.argsort(1)
    r = x-2*x.mean(1,keepdims=True)
    o = template[::-1][rank.argsort(1)]
    assert (r.argsort(1)==rank).all() and (o.argsort(1)==rank).all()
    return (x,r,o,*rank[:,[-1,-2,-3]].T)


def panels(seed):
    template = order_stat_means()
    calib = np.random.default_rng(seed+3).normal(size=(4096,10))
    return ({n:ordinary(seed,n,template) for n in (8192,32768)},calib,calib.argsort(1)[:,-2],
            cases(7,3,seed+1,8192),cases(9,1,seed+2,8192))


def metrics(w, panel, calib, label):
    x,r,o,top,y,third = panel
    rows = np.arange(len(x))
    def logits(v):
        return advance(w, np.zeros((len(v),16)), v) @ w.Wo.T
    z = logits(x)
    yz = z[rows,y]
    pred = z.argmax(1)
    flip = (logits(r).argmax(1)!=pred).mean()
    order = (logits(o).argmax(1)==y).mean()
    tau = scale(logits(calib), label)
    ce = (logsumexp(z,1)-yz).mean()
    tuned = (logsumexp(z*tau,1)-tau*yz).mean()
    rms = np.sqrt(z.var(1).mean())
    ties = ((z==z.max(1,keepdims=True)).sum(1)>1).mean()
    p = softmax(z,axis=1)
    py = p[rows,y]
    neg = ((p<(1-A)*.1).sum()-(py<(1-A)*.1).sum())/(9*len(y))
    f2 = np.square(p-.1).sum(1)
    wrong = 1-np.square(py-.1).sum()/(.9*f2.sum())
    nk = f2-(1+A)*(py-.1)+.9*A
    normN = f2-2*(py-.1)+.9
    normK = f2-2*A*(py-.1)+.9*A*A
    cosine = nk.mean()/np.sqrt(normN.mean()*normK.mean())
    return [(pred==y).mean(),order,flip,ce,tau,tuned,rms,ties,(pred==top).mean(),
            (pred==third).mean(),py.mean(),(py>A+.1*(1-A)).mean(),neg,wrong,cosine]


def quartet(w,q):
    h = advance(w,np.zeros((*q.prefix.shape[:2],16)),q.prefix)
    f = advance(w,h[:,None],q.suffix[None])
    z = f @ w.Wo.T
    margin, ok = wins(z,q.target)
    weight = q.mass.min(0)
    weight /= weight.sum()
    branch = (q.mass*ok.mean(0)).sum(1)/q.mass.sum(1)
    m = margin.sum((0,1))
    norm = abs(margin).sum((0,1))
    all4 = weight @ ok.all((0,1))
    pair = weight @ (margin>0).all((0,1))
    assert pair >= all4-1e-14
    out = [all4,pair,*branch,weight@(m>1e-10*(1+norm)),weight@m,(weight@m)/(weight@norm)]
    if q.suffix.shape[-1]!=1:
        return out
    a,b = q.target[0]
    i = np.argmax(abs(w.Wi)*w.Wo[:9].std(0))
    fi = f[...,i]
    dm = fi[0]-fi[1]
    delta = dm[0]-dm[1]
    effect = delta*(w.Wo[a,i]-w.Wo[b,i])
    cap = abs(w.Wi[i]*(w.Wo[a,i]-w.Wo[b,i]))*(q.suffix[0,:,0]-q.suffix[1,:,0])
    assert np.max(abs(effect)-cap) < 1e-9
    bound = weight @ cap
    assert bound>0
    change = weight @ ((fi[:,0]>0)!=(fi[:,1]>0)).mean(0)
    useful = weight @ (effect>1e-10*(1+norm))
    edit = delta[:,None] * w.Wo[:,i]/4
    def joint(e):
        return weight @ wins(z+e,q.target)[1].all((0,1))
    cut = joint(-JOIN*edit)
    sham = (joint(JOIN[:,:1]*edit)+joint(-JOIN[:,:1]*edit))/2
    return out+[i,weight@effect,(weight@effect)/bound,(weight@abs(effect))/bound,
                change,useful,cut,sham,sham-cut]


def summarize(row,panel,step):
    w = unpack(row.astype(float),16,10)
    ordinary,c,y,q7,q9 = panel
    vals = metrics(w,ordinary[32768 if step in KEY else 8192],c,y)
    vals.extend(quartet(w,q7))
    vals.extend(quartet(w,q9))
    assert np.isfinite(vals).all() and len(vals)==len(FIELDS)
    return vals


def check():
    from scipy.optimize import minimize_scalar
    from experiments.reversal_gates import audit
    from az.field import pack
    test = panels(PILOT)
    for s in range(5):
        w = checkpoint(s, 2**(20+2*s))
        vals = dict(zip(FIELDS,summarize(pack(w),test,4096)))
        for k,q in zip('79', test[-2:]):
            ref = measure(w,q)
            observed = [vals[name+k] for name in ('H','L','pair','R','positiveI')]
            np.testing.assert_allclose(observed, np.array(ref)[[0,1,4,5,8]], atol=1e-13)
        _,units,_ = audit(w,q)
        np.testing.assert_allclose([vals['Ii'],vals['I9']],[units[vals['id']],units.sum()],atol=1e-11)
        x,y = test[1:3]
        z = advance(w,np.zeros((len(x),16)),x) @ w.Wo.T
        z -= z[np.arange(len(y)),y,None]
        f = lambda s: logsumexp(z*s,axis=1).mean()
        opt = minimize_scalar(f, bounds=(1e-6,1024),method='bounded')
        assert abs(opt.fun-f(vals['mult']))<1e-8
    print('Pilot s0..4 different steps, all quartets vs reversal.measure, gate vs audit and calibration vs Brent passed.')


def score(seed,panel,other):
    raw = np.load(CACHE/f'train{seed}.npz')
    main = np.full((len(STOP),len(TIMES),len(FIELDS)),np.nan)
    repeat = np.full_like(main,np.nan)
    for i,arm in enumerate(STOP):
        data = raw[arm]
        assert data.shape == (len(dates(arm)),432)
        for j,step in enumerate(dates(arm)):
            if step < 1024:
                continue
            if arm in FORK and step <= FORK[arm][1]:
                idx = list(STOP).index(FORK[arm][0])
                main[i,j],repeat[i,j] = main[idx,j],repeat[idx,j]
                continue
            main[i,j] = summarize(data[j],panel,step)
            if (step in KEY and arm in tuple('NKPU')) or (step==4096 and arm in ('F','T','M','A','B','C','D')):
                repeat[i,j] = summarize(data[j],other,step)
    np.save(CACHE/f'score{seed}.npy', np.stack([main,repeat]))
    return digest([main,repeat])


if __name__=='__main__':
    start = time.monotonic()
    if sys.argv[1]=='check':
        check()
    else:
        first,count = map(int,sys.argv[2:])
        panel,other = panels(TEST),panels(TEST+10)
        for seed in range(first,first+count):
            hashed = score(seed,panel,other)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
            print(f'score {seed} hash={hashed} wall={time.monotonic()-start:.2f}s CPU={time.process_time():.2f}s RSS={rss:.1f}MiB')
            assert rss < 1800
    print(f'CPU scoring elapsed={time.monotonic()-start:.3f}s CPU={time.process_time():.3f}s')
