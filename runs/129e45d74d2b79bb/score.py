"""FP64 natural choices, strict quartets, contrast loss and gate dependence."""
import resource
import sys
import time

import numpy as np
from scipy.special import logsumexp

from az.model import W
from experiments.reversal import advance,cases,measure
from spec import CACHE,KEYS,PILOT,TEST,digest

QFIELDS = ('R10 pair H L old2H oldML lastH lastL positiveI I Dloss G unit Ii cap align Gfixed '
           'R9 pair9 H9 L9 Rcut Rsham Rextra').split()
IFIELDS = ('acc iidH iidL middle ce tie rank1 rank2 rank3 rank4plus rankmean y_rank '
           'sameC sameE bothwrongC bothwrongE').split()
FIELDS = QFIELDS + IFIELDS
EXTRA = [('T',0),('N',0),('I',0)]
SAVED = KEYS + EXTRA
SIGN = np.array([[1.,-1.],[-1.,1.]])[:,:,None,None]


def unpack(x):
    a = x.astype(float)
    return W(a[:16],a[16:272].reshape(16,16),a[272:].reshape(10,16))


def receiver(w):
    return np.argmax(abs(w.Wi)*w.Wo[:9].std(0))


def panel(seed,nq,ni):
    q = cases(9,1,seed,nq)
    x = np.random.default_rng(seed+2).normal(size=(ni,10))
    order = x.argsort(1)
    y,m = order[:,-2:].T
    w = q.mass.min(0)
    return (q,w/w.sum(),q.mass/q.mass.sum(1,keepdims=True)), (x,y,m,(10-order.argsort(1)).astype(np.int8))


def gather(z,y):
    return np.take_along_axis(z,y[...,None],-1)[...,0]


def strict(z,v):
    return (z>=v[...,None]).sum(-1)==1


def quartets(w,qdata,fixed):
    q,mass,branch = qdata
    a,b = q.target[0]
    h8 = advance(w,np.zeros((*q.prefix.shape[:2],16)),q.prefix[...,:8])
    h9 = np.maximum(h8@w.Wh.T+q.prefix[...,8:]*w.Wi,0)
    h = np.maximum((h9@w.Wh.T)[:,None]+q.suffix[None]*w.Wi,0)
    z = h@w.Wo.T
    d = gather(z,q.target)
    other = gather(z,q.target[::-1])
    ok = strict(z,d)
    margin = d-other
    r = mass@ok.all((0,1))
    pair = mass@(margin>0).all((0,1))
    assert r <= pair+1e-12

    def rates(good):
        return (branch*good.mean(0)).sum(1)

    interaction = margin.sum((0,1))
    scale = abs(margin).sum((0,1))
    pos = mass@(interaction>1e-10*(1+scale))
    dl = (q.mass.prod(0)/(2*q.mass.sum(0)))@interaction/len(a)
    i = receiver(w)

    def read(j):
        change = (h[0,0,:,j]-h[1,0,:,j])-(h[0,1,:,j]-h[1,1,:,j])
        gain = w.Wo[a,j]-w.Wo[b,j]
        effect = gain*change
        cap = abs(w.Wi[j]*gain)*(q.suffix[0,:,0]-q.suffix[1,:,0])
        assert (abs(effect)-cap).max() < 1e-7*max(1,cap.max())
        u = mass@effect
        c = mass@cap
        return u/max(c,1e-30),u,c,change

    G,Ii,cap,change = read(i)
    contrast = mass@interaction
    row = [r,pair,*rates(ok),*rates(strict(z,other)),*rates(strict(z,z[...,9])),pos,contrast,dl,
           G,i,Ii,cap,contrast/max(mass@scale,1e-30),read(fixed)[0]]
    f9 = np.maximum((h8@w.Wh.T)[:,None]+q.suffix[None]*w.Wi,0)
    z9 = np.maximum(f9@w.Wh.T+q.prefix[:,None,:,8:]*w.Wi,0)@w.Wo.T
    y9 = np.where(q.target==8,9,q.target)
    t = gather(z9,y9)
    ok9 = strict(z9,t)
    row += [mass@ok9.all((0,1)),mass@(t>gather(z9,y9[::-1])).all((0,1)),*rates(ok9)]

    def after(logits):
        return mass@strict(logits,gather(logits,q.target)).all((0,1))

    shift = change[:,None]*w.Wo[:,i]/4
    cut = after(z-SIGN*shift)
    sham = sum(after(z+s*SIGN[:,:1]*shift) for s in (-1,1))/2
    return row+[cut,sham,sham-cut]


def ordinary(w,data):
    x,y,top,rank_table = data
    z = advance(w,np.zeros((len(x),16)),x)@w.Wo.T
    target = gather(z,y)
    hit = strict(z,target)
    choice = z.argmax(1)
    valid = strict(z,gather(z,choice))
    rank = gather(rank_table,choice)
    true_rank = 1+(z>target[:,None]).sum(1)
    row = [hit.mean(),hit[top==9].mean(),hit[(top!=9)&(y!=9)].mean(),hit[y==9].mean(),
           (logsumexp(z,axis=1)-target).mean(),1-valid.mean(),
           *(np.mean(valid&(rank==j)) for j in (1,2,3)),np.mean(valid&(rank>=4)),rank.mean(),true_rank.mean()]
    return row,(choice.astype(np.int8),valid,hit)


def evaluate(array,sample):
    fixed = receiver(unpack(array[len(KEYS)]))
    out = np.empty((len(SAVED),len(FIELDS)))
    choices = {}
    for j,(key,row) in enumerate(zip(SAVED,array,strict=True)):
        w = unpack(row)
        metrics,choices[key] = ordinary(w,sample[1])
        out[j,:-4] = quartets(w,sample[0],fixed)+metrics
    for j,(a,t) in enumerate(SAVED):
        choice,valid,hit = choices[a,t]
        for i,s in enumerate(('AC','AE')):
            c,v,h = choices[s,t] if t else choices['T',0]
            agree = (choice==c)&v&valid
            out[j,-4+i] = agree.mean()
            out[j,-2+i] = np.mean(agree & ~hit & ~h)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:,FIELDS.index('rank2')],out[:,FIELDS.index('acc')],atol=0,rtol=0)
    return out


def check(nq,ni):
    from az.zoo import checkpoint
    sample = panel(PILOT,nq,ni)
    models = [checkpoint(seed,2**26) for seed in range(5)]
    for w in models:
        obs = quartets(w,sample[0],receiver(w))
        ref = measure(w,sample[0][0])
        np.testing.assert_allclose([obs[QFIELDS.index(k)] for k in ('H','L','pair','R10','positiveI')],
                                   [ref[k] for k in (0,1,4,5,8)],atol=1e-13)
    print('s0..4 direct R10,pair,H,L,positiveI match experiments.reversal.')
    start = time.process_time()
    rows = np.array([np.concatenate([v.ravel() for v in w]) for w in models])
    stats = evaluate(rows[np.arange(len(SAVED))%5],sample)
    print('synthetic timing on archive',nq,ni,'states',stats.shape,'CPU per panel',time.process_time()-start)


def matrix(src,w):
    return np.concatenate([w,src[[0,5,8]]])


def score(first,count,nq,ni):
    samples = [panel(TEST+j,nq,ni) for j in range(2)]
    for seed in range(first,first+count):
        start = time.process_time()
        with np.load(CACHE/f'train{seed}.npz') as z:
            rows = matrix(z['src'],z['w'])
        assert (CACHE/f'forecast{seed}.npz').exists()
        scores = np.stack([evaluate(rows,s) for s in samples])
        np.save(CACHE/f'score{seed}.npy',scores)
        print(seed,digest((scores,)),'CPU',round(time.process_time()-start,3),
              'peak RSS MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))


if __name__=='__main__':
    if sys.argv[1]=='check':
        check(*map(int,sys.argv[2:]))
    else:
        score(*map(int,sys.argv[1:]))
