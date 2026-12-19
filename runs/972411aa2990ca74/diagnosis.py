"""Descriptive follow-through: answer substitutions and survival of shared derivative paths."""
import argparse
import time

import numpy as np
import torch

from az import response
from core import AGE, BATCH, N, STEPS, STOP, TIMES, batch, hazard, network, residuals, seed
from events import ARMS, INJECT, normals
from report import Scores, ratio
from run import COUNT, get

TICKS = np.array([4,8,16,32,64,128])


def cumulative(bank):
    s = bank['s']
    m = -bank['state'][1]/4096.
    val, U = response.modes(bank['H'],s)
    z = response.propagate(val, STEPS[:-1], AGE, moment=(m*s) @ U) @ U.T
    c = hazard(bank['c'],z).cumsum()
    np.testing.assert_allclose(-np.expm1(-c[:STOP]), bank['risk'], atol=1.e-12)
    return c


def support(i, k, e, s):
    """Size of each synthetic pulse relative to actually toggling that gate."""
    rng = np.random.default_rng(seed(i,k+2))
    for _ in range(int(e['t'])-1):
        rng.standard_normal((BATCH,N))
    x,y = batch(rng,np.float64)
    w = network(e['before'][0,0])
    data = residuals(w,x,y)
    t,row,unit = e['flips'][0]
    g, j, a, hr, hu, lr, lu = e['loc']
    out = []
    for name,(token,r,u) in zip('GKCHLhl',[(t,row,g),(j,row,unit),(t,a,unit),(t,hr,hu),(t,lr,lu),(t,hr,hu),(t,lr,lu)]):
        b, loss = normals(w,x,data,token,[r],[u])
        ref = np.linalg.norm(b*s)*abs(loss[0])/BATCH
        forced = np.linalg.norm(e['inj'][INJECT.index(name)]*s)
        pre = data[0][token] @ w.Wh[u]+w.Wi[u]*x[:,token]
        out.append((forced/max(ref,1e-100), abs(pre[r])/max(np.sqrt((pre**2).mean()),1.e-100), ref))
    return np.array(out)


def trial(i, k, c, s):
    e, f = (get('event',i,k,fp) for fp in (False, True))
    z, w = (get('path',i,k,fp) for fp in (False, True))
    p = get('online', i, k)
    t, u = int(e['t']), int(f['t'])
    r = dict(t=t, u=u, at=np.zeros(len(TICKS)), survival=np.zeros((4,len(TICKS)),bool),
             transfer=np.zeros(3,bool), common=np.zeros(2,int), magnitude=np.zeros(2),
             both=np.zeros((2, len(TIMES),3)), first=0, early=np.zeros(3,int),
             effect=np.zeros((len(TIMES), len(ARMS), 12),int), alt=np.zeros((7,3)))
    if u <= STOP:
        r['transfer'] = (p['when']==u) & np.all(f['flips'][0]==p['sites'][:,:3],axis=1)
    if t > STOP:
        return r
    r['alt'] = support(i,k,e,s)
    r['at'] = np.exp(c[t-1]-c[t+TICKS-1])
    r['first'] = len(e['flips'])
    risk = np.stack([z['count'][:, ARMS.index('R')], z['versus'][:,ARMS.index('B')],
                     z['versus'][:,ARMS.index('I')], z['count'][:,ARMS.index('E')]])
    r['survival'] = risk.cumsum(1)[:,TICKS-1]==0
    common = risk[1].cumsum()==0
    r['common'] = [(risk[3]*common).sum(),risk[3].sum()]
    r['early'] = [common.sum(), np.count_nonzero(risk[3]*common), np.count_nonzero(risk[3])]
    r['magnitude'] = [np.linalg.norm(e['j']), np.linalg.norm(e['j']-(e['bit']-e['grad'][0]))]
    r['effect'] = z['event_choices'].sum(-1)
    if u <= STOP:
        for j, a in enumerate((z,w)):
            x = a['event_choices'].sum(-1)
            r['both'][j] = np.column_stack((x[:,1,1],x[:,4,1],x[:,4,5]))
    return r


def report(starts):
    print('\nDescriptive outcomes declared blind. Conditioning on mask agreement or actual errors is not a blind forecast.')
    rows=[]
    for i in starts:
        bank = get('cut', i)
        c = cumulative(bank)
        rows.extend(trial(i,k,c,bank['s']) for k in range(2))
    data = {key:np.stack([d[key] for d in rows]) for key in rows[0]}
    b = Scores(len(starts),starts[0]<0)
    seen = data['t']<=STOP
    seen32 = data['u']<=STOP
    both = seen&seen32
    n = b.total(seen)
    print('Synthetic pulses: rescaling factor vs literal gate toggle and |preactivation|/rms [10%,50%,90%,max], zero literal norm')
    for k, arm in enumerate('GKCHLhl'):
        vals = data['alt'][seen,k]
        print(arm,np.quantile(vals[:,:2], [.1,.5,.9,1.],axis=0).T, np.sum(vals[:,2]==0))
    print('Exact first T and site recall in FP32 of forecasts from FP64 clean stream. Address only, no orientation.')
    for k,a in enumerate(('tangent', 'meanH', 'moment')):
        b.score(a+' to FP32', ratio(b.total(data['transfer'][:,k]), b.total(seen32)))
    print('I vs E exact F1 where both precisions had events', both.sum())
    for k,h in enumerate(TIMES):
        D = data['both'][:,:,k]
        f = ratio(2*b.total(D[:,:,2]),b.total(D[:,:,0]+D[:,:,1]))
        print('h',h,'FP64, FP32',f[0])
        b.score('FP32−FP64 F1',f[:,1]-f[:,0])

    print('\nShared masks through h after T. All observed events including multiples.')
    p, keep = data['at'],data['survival']
    print('Denominators',seen.sum(), 'single', (data['first']==1).sum())
    print('h | predicted residual survival, observed R-A B-E I-E E-A | Brier R-A, B-E vs leave-one-start-out constant')
    for k,h in enumerate(TICKS):
        obs = keep[:,:,k]
        totals = obs.sum(0)
        excl = totals-obs.reshape(-1,2,4).sum(1).repeat(2,0)
        count = seen.sum()-seen.reshape(-1,2).sum(1).repeat(2)
        held = ratio(excl, count[:,None])
        loss = ((obs-p[:,k,None])**2)[seen].mean(0)
        const = ((obs-held)**2)[seen].mean(0)
        print(h, p[seen,k].mean(),totals/seen.sum(),loss[:2],const[:2])
        b.score('B−E survival minus R−A', ratio(b.total(obs[:,1]*1.-obs[:,0]),n))
        b.score('B−E survival vs predicted', ratio(b.total(obs[:,1]-p[:,k]),n))
    print('B/E repeated mask differences vs A until B and E disagree. Censor at h=128; do not count the differing batch.')
    q = data['common'][seen]
    print('shared count, total E-A, episodes sharing >=1, >=100, >=1000', q.sum(0), (q[:,0,None]>=[1,100,1000]).sum(0))
    print('shared crossings per episode, quantiles', np.quantile(q[:,0],[0,.25,.5,.75,.9,1]))
    print('shared changing batches, all changing batches',data['early'][:,1:].sum(0))
    b.score('shared count fraction',ratio(b.total(data['common'][:,0]),b.total(data['common'][:,1])))
    b.score('at least 100 shared',ratio(b.total(data['common'][:,0]>=100),n))

    print('\nRelative to E changes: preserved exact, restored to A, third choices, newly introduced. New changes also divided by E count.')
    x = data['effect']
    for k,h in enumerate(TIMES):
        base = x[:,k,1,1]
        for name in 'RJYIBSK':
            arm = x[:,k,ARMS.index(name)]
            count, match, vs = arm[:,1],arm[:,5],arm[:,7]
            restored = vs+match-count
            third = base+count-vs-2*match
            new = vs+match-base
            cells = np.stack([match, restored, third, new],axis=1)
            assert np.all(cells>=0) and np.array_equal(cells[:,:3].sum(1),base)
            print(h,name,cells.sum(0),ratio(cells.sum(0),base.sum()))
            if name in 'RB':
                b.score(name+' restored all E changes',ratio(b.total(restored),b.total(base)))
                b.score(name+' new relative to E',ratio(b.total(new),b.total(base)))
    print('Behavior at h128 by time, censoring tails included as strata only when a T exists')
    x = x[:,-1]
    j = ARMS.index('B')
    for a, z in ((1,16),(17,64),(65,128)):
        sel = (data['t']>=a)&(data['t']<=z)
        cnt = x[sel].sum(0)
        print(a,z,sel.sum(),'changes E R B and hits, F1',cnt[1,1],cnt[2,1],cnt[j,1],cnt[j,5],
              ratio(2*cnt[j,5],cnt[j,1]+cnt[1,1]))
    print('Single-site fidelity in raw gradient units; use scaled primary instead for all events.')
    mask = data['first']==1
    a,c = (data['magnitude'][mask]**2).sum(0)
    print('raw rel SSE 1 site',ratio(c,a))
    for name in 'IOGCKWSPQDY':
        m = ARMS.index(name)
        f = ratio(2*b.total(x[:,m,5]),b.total(x[:,m,1]+x[:,1,1]))
        bit = ratio(2*b.total(x[:,j,5]),b.total(x[:,j,1]+x[:,1,1]))
        b.score('B F1 minus '+name, bit-f)
        b.score(name+' vs B amount', ratio(b.total(x[:,m,1]),b.total(x[:,j,1])))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lo', type=int, nargs='?', default=0)
    parser.add_argument('hi', type=int, nargs='?', default=COUNT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report(range(args.lo,args.hi))
    print('CPU s', time.process_time())
