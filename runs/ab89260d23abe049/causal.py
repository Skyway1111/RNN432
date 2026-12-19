"""Equalize d across two histories while preserving each history's midpoint."""
import sys
from typing import NamedTuple

import numpy as np

from base import CACHE, NAMES, STARTS, STATES, Cases, archive, mat, net, step, zoo
from forecast import cuts, digest, divide, dot, panels, rms

BRANCH = ['00','01','10','11']
ORDER = np.array([1.,-1.])[None,None,:,None]


def shams(c, rng):
    square = (c.d/c.scale)**2
    for _ in range(4):
        perm = rng.permuted(np.broadcast_to(np.arange(16),square.shape), axis=-1)
        cost = np.take_along_axis(square,perm,axis=2)
        left = c.radius2[...,None] - (cost.cumsum(2)-cost)
        f = np.sqrt(divide(left.clip(0,cost),cost))
        fraction = np.empty_like(f)
        np.put_along_axis(fraction,perm,f,axis=2)
        yield fraction*c.d


def labels(c):
    q = c.q
    top = np.column_stack([q.a,q.b])
    both = np.where(q.high[:,c.j] < q.high[:,3],6+c.j,9)
    # axes are row, blocker, orientation, final input
    return np.stack([np.stack([top[:,::-1],top],2),
                     np.stack([top,np.broadcast_to(both[:,None],top.shape)],2)],1)


def resume(c, e):
    h = c.c[:,:,None] + ORDER*(c.d-e)[:,:,None]
    assert h.min() >= -1e-12
    h = h.clip(0.)
    for x in c.tails:
        h = step(c.w,h,x[:,None,None])
    end = step(c.w,h[:,:,:,None],c.ends[:,None,None])
    return mat(end,c.w.O)


class Outcome(NamedTuple):
    f: np.ndarray
    win: np.ndarray
    correct: np.ndarray

    def g(self):
        return self.f[:,:,1]-self.f[:,:,0]

    def D(self):
        g = self.g()
        return g[:,0]-g[:,1]

    def branches(self):
        return self.correct.mean(2).reshape(len(self.f),4)

    def six(self):
        return (self.branches()[:,:3]==1).all(1).astype(float)


def score(c, e, y):
    z = resume(c, e)
    rows = np.arange(len(z))
    f = (z[rows,:,:,:,c.q.a] - z[rows,:,:,:,c.q.b])
    true = np.take_along_axis(z,y[...,None],axis=-1)
    return Outcome((f[:,:,0]-f[:,:,1])/2,z.argmax(-1),(z>=true).sum(-1)==1)


def effect(y, ref, trial):
    e = ref.D()-trial.D()
    change = (trial.win!=ref.win).mean(2).reshape(len(e),4)
    loss = ref.branches()-trial.branches()
    other = (trial.win==y[:,:,::-1]).mean(2).reshape(len(e),4)
    false = ((trial.win==y[:,:,::-1]) & ref.correct).mean(2).reshape(len(e),4)
    return dict(E=e, a0=ref.g()[:,0]-trial.g()[:,0], a1=trial.g()[:,1]-ref.g()[:,1],
                strict=ref.six()-trial.six(), old=loss[:,:3].mean(1), both=loss[:,3],
                false=false[:,:3].mean(1), other=other[:,:3].mean(1),
                **{f'{k}{j}':v[:,i] for i,j in enumerate(BRANCH)
                   for k,v in [('L',loss),('X',change)]})


def measure(c, rng, detail):
    y = labels(c)
    ref = score(c,0,y)
    p = c.q.p
    pred = c.predict()
    base, unif, mag, g0, g1 = pred.T
    g = ref.g()
    val = dict(G0=g[:,0], G1=g[:,1], D=ref.D(), F=abs(ref.f).mean((1,2)),
               six=ref.six(), pred=base, upred=unif, mag=mag, mid0=g0, mid1=g1,
               radius0=c.fraction[:,0], radius1=c.fraction[:,1],
               **{f'acc{j}':ref.branches()[:,i] for i,j in enumerate(BRANCH)})
    edits = {'T':[c.e], 'U':[c.uniform]}
    if detail:
        edits.update(B=[c.e*.5],R=list(shams(c,rng)))
    for arm,group in edits.items():
        outcomes = []
        for e in group:
            assert (abs(c.d-e) <= abs(c.d)+1e-12).all()
            r2 = dot(e/c.scale, e/c.scale)
            assert np.allclose(r2,c.radius2*(.25 if arm=='B' else 1),rtol=1e-10,atol=1e-11)
            outcomes.append(effect(y, ref, score(c,e,y)))
        for k in outcomes[0]:
            val[arm+k] = np.mean([o[k] for o in outcomes],axis=0)
    truth = val['TE']
    oracle = (g*c.fraction) @ np.array([1.,-1.])
    rising = c.q.high[:,c.j]<c.q.high[:,3]
    val.update(zero=truth**2, mse=(truth-base)**2, mseU=(truth-unif)**2,
               mseO=(truth-oracle)**2, mseD=(truth-ref.D())**2,
               sign=(np.sign(truth)==np.sign(base)), alive=(truth!=0),
               posE=(truth>0), absE=abs(truth), residual=(ref.D()-truth)**2,
               energy=ref.D()**2, cmp=(truth-val['UE'])**2, cmpErr=(truth-val['UE']-base+unif)**2,
               Dr=ref.D()*rising, Er=truth*rising, rising=rising)
    avg = {k:p@v for k,v in val.items()}
    for b in (0,1):
        d = c.d[:,b]
        total = dot(d / c.scale,d / c.scale)
        avg[f'norm{b}'] = p @ total
    return avg, pred


def collect(w,qs,detail=True):
    scales = rms(w)
    out,predictions = [],[]
    for j,q in enumerate(qs):
        rng = np.random.default_rng(936103+j)
        stats,pred = zip(*(measure(c,rng,detail) for c in cuts(w,q,scales)))
        out.append([[*s.values()] for s in stats])
        predictions.append(pred)
    return np.array(list(stats[0])), np.array(out), np.array(predictions)


def evaluate(state,arms):
    qs = panels(state)
    summaries, pred = [],[]
    for seed in STARTS:
        names, values, predictions = collect(net(arms,state,seed),qs,state=='N64')
        summaries.append(values)
        pred.append(predictions)
    expected = next(r for r in (CACHE/'forecast').read_text().splitlines() if r.startswith(state+' '))
    assert digest(np.stack(pred)) in expected and np.isfinite(summaries).all()
    np.savez_compressed(CACHE/f'{state}.npz',fields=names, data=np.stack(summaries))
    print('Committed forecast matched',state, np.shape(summaries),digest(np.stack(summaries)))


def finals(smoke):
    qs = [Cases(s,256) for s in (936003,936004)] if smoke else panels('N64')
    models = [(name,zoo(name)) for name in NAMES]
    models += [(f's2_{t}',zoo('s2',t)) for t in (65536,131072)]
    vals = []
    for name,w in models:
        keys,v,_ = collect(w,qs)
        vals.append(v)
        if smoke:
            row = dict(zip(keys,v.mean((0,1))))
            print(name, *(f'{k}={row[k]:.5f}' for k in ['D','TE','UE','RE','Tstrict','Ustrict','Told','Tboth']))
    if not smoke:
        np.savez_compressed(CACHE/'zoo.npz',fields=keys,data=np.stack(vals),models=[n for n,_ in models])


if __name__=='__main__':
    mode = sys.argv[1]
    if mode in ('smoke','zoo'):
        finals(mode=='smoke')
    else:
        weights = archive()
        for name in (STATES if mode=='all' else sys.argv[1:]):
            evaluate(name,weights)
