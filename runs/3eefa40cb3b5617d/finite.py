"""Probe finite tails with the same frozen fit. Compare with a bonus to both prefix leaders."""
import sys
from time import process_time, monotonic
from resource import getrusage, RUSAGE_SELF

import numpy as np
from scipy.special import ndtr

from cases import Data, GROUPS, HERE, ROOT, Net, Prefix, weights, strict
from learn import linear, perf
from bounds import guarded_interval
from score import pair_contrast
from study import assemble, save
from tails import band, COUNTS, coverage

ALPHA = (.025, 1.e-4, 1.e-12, 1.e-32, 1.e-128)
NAMES = ('W', 'guard95', '4', '12', '32', '128', 'high', 'low', 'both', 'on', 'rest', 'offset',
         'on12', 'offset12', 'bonus', 'bonusLast')
LEVELS = np.array([0.,.25,.5,1.,2.,4.,6.,8.,12.,20.])


def bonus(net, data, tau):
    """Calibration only. Use two parameters in held validation units."""
    p = Prefix(net, data.p)
    v = np.maximum(data.inputs(p, net),0.)@net.O.T
    y = data.truth()
    active = np.zeros_like(v)
    active[np.arange(len(v))[:,None], p.positions[data.owner]] = 1.
    best = np.full(2,-np.inf)
    chosen = np.zeros((2,2))
    for b in LEVELS*tau:
        modified = v+b*active
        for c in tau*np.r_[0., LEVELS[1:7], -LEVELS[1:7]]:
            modified[:,-1] = v[:,-1]+c
            utility = perf(modified, y, data.counts)@[.12,1.,.05]
            for k in ((0,1) if c==0 else (1,)):
                if utility > best[k]:
                    chosen[k] = b,c
                    best[k] = utility
    return chosen


def shifts(net,p,beta,dose,safety):
    u = dose*np.tanh(linear(p.features('P'),beta))
    t = {}
    for a,name in zip(ALPHA,NAMES[1:6]):
        lo,hi = band(p,net,a,safety)
        t[name] = u*np.where(u>0.,hi,-lo)
    hz = p.r+p.ranks[:,0,None,None]*net.a
    lz = p.r+p.ranks[:,1,None,None]*net.a
    on = ((hz>0.)&(lz>0.)).all(1)
    inf_high = ((hz>0.)==(net.a>0.)).all(1)
    inf_low = ((lz>0.)==(net.a<0.)).all(1)
    b = t['guard95']
    # Retain a shift only if the original stable activation extends to the other infinite tail.
    t.update(high=b*inf_low,low=b*inf_high,both=b*(inf_low & inf_high),
             on=b*on,rest=b*(~on),on12=t['12']*on)
    return t


def evaluate(net,final,data,beta,dose,chosen):
    p = Prefix(net, data.p)
    lo, hi, _, safety = guarded_interval(net,data.p,p)
    t = shifts(net,p,beta,dose,safety)
    v = data.inputs(p,net)
    logits = {'W':np.maximum(0.,v)@net.O.T}
    for name, change in t.items():
        assert np.all(abs(change)<=p.box)
        logits[name] = np.maximum(0.,v+change[data.owner])@net.O.T
    for key in ('','12'):
        logits['offset'+key] = logits['W']+(t['on'+key]@net.O.T)[data.owner]
    for key,(b,c) in zip(('bonus','bonusLast'),chosen):
        proposal = logits['W'].copy()
        proposal[np.arange(len(v))[:,None],p.positions[data.owner]] += b
        proposal[:,-1] += c
        logits[key] = proposal

    q,i,j = data.counts
    gold = data.truth()
    y = gold[:4*q].reshape(q,4)
    W = strict(logits['W'][:4*q],gold[:4*q])
    G = ~W & strict(final.feed(data.full()[:4*q])@final.O.T, gold[:4*q])
    base = pair_contrast(logits['W'][:4*q].reshape(q,4,-1),y).mean(1)
    h,l = data.hl.T
    m,s = p.ranks[:q].T
    hit = ndtr(-h)/ndtr(-m)
    miss = ndtr(l)/ndtr(s)
    minimum = np.minimum(hit,miss)
    rank = data.sample_rank()
    rows = []
    for name in NAMES:
        z = logits[name]
        win = strict(z[:4*q],gold[:4*q])
        acc = z[4*q:4*q+i].argmax(1)==gold[4*q:4*q+i]
        good = z[-j:].argmax(1)==gold[-j:]
        d = pair_contrast(z[:4*q].reshape(q,4,-1),y).mean(1)
        equal = abs(d-base)<1.e-10*(1.+abs(base))
        if name in ('W','offset','offset12','both','bonus','bonusLast'):
            guaranteed = np.ones(q,bool)
        elif name=='high':
            guaranteed = hit>.025
        elif name=='low':
            guaranteed = miss>.025
        elif name in ('on','rest','on12'):
            guaranteed = minimum>(1.e-12 if name=='on12' else .025)
        else:
            guaranteed = minimum>ALPHA[NAMES.index(name)-1]
        assert np.all(equal[guaranteed]), (name, abs(d-base)[guaranteed].max())
        rows.append([win.sum(),acc.sum(),good.sum(),(G&win).sum(),(G&win&equal).sum(),
                     (~equal).sum(),(win&~W).sum(),(W&~win).sum(),(acc & (rank==3)).sum()])
    # For every row in the supported band the additive expression is identical.
    for key, alpha in (('', .025), ('12', 1.e-12)):
        iq = minimum>alpha
        actual, offset = logits['on'+key], logits['offset'+key]
        np.testing.assert_allclose(actual[:4*q].reshape(q,4,-1)[iq],
                                   offset[:4*q].reshape(q,4,-1)[iq],atol=1.e-10,rtol=1.e-11)
    wrong = [(logits['on'+key].argmax(1)!=logits['offset'+key].argmax(1)).sum() for key in ('','12')]
    return dict(counts=np.array(rows),measure=np.array([q,i,j,G.sum(),(rank==3).sum()]),bonus=chosen,
                mismatch=np.array(wrong))


def run(group, count=None):
    ids, ww = weights(group)
    start, wall = process_time(),monotonic()
    n = count or len(ids)
    with np.load(HERE/f'tails_{group}.npz') as z:
        beta,dose = z['beta'],z['choice'][:,0]
        np.testing.assert_array_equal(z['ids'],ids)
    with np.load(HERE/f'fit_{group}.npz') as z:
        tau = z['tau']
    out = []
    for j in range(n):
        seed = ROOT+5000+GROUPS[group][0]+j
        net = Net.read(ww[j,0])
        final = Net.read(ww[j,-1])
        chosen = bonus(net,Data(seed,(1024,4096,1024),10,30),tau[j])
        r = evaluate(net,final,Data(seed,COUNTS,10,40), beta[j],dose[j],chosen)
        r['ids'] = ids[j]
        out.append(r)
        if (j+1)%16==0 or j+1==n:
            print('finite',group,j+1,'CPU %.3f wall %.3f RSS KiB %d' %
                  (process_time()-start,monotonic()-wall,getrusage(RUSAGE_SELF).ru_maxrss),flush=True)
    if count is None or (HERE/f'finite_{group}.npz').exists():
        save(HERE/f'finite_{group}.npz',assemble(out),count)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
