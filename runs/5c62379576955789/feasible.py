"""How much of a pure local mixed edit permits nonnegative activations?"""
import sys

import numpy as np

from az.field import unpack
from cubes import PARITY, diff, route, sample, shape, signal
from triples import FIT, SAVE, Results, answer, center, digest, stamp, weights


def limit(h,v):
    # The correction is constant within each parity group, leaving one bound per sign.
    lo = -h[PARITY<0].min(0)
    hi = h[PARITY>0].min(0)
    return np.clip(v,lo,hi)


def inspect(w,data,t):
    x,ij,alt=data
    a,r,o=w
    h,d,_,lin = route(w,x,ij,alt,t)
    chi = PARITY[:,None,None]
    v = (d-lin)/8
    safe = limit(h,v)
    pure = h-chi*v
    feasible = h-chi*safe
    clipped = np.maximum(pure,0)
    assert feasible.min()>=0
    for j in (1,2,4):
        assert np.max(abs((feasible-h)+(feasible-h)[np.arange(8)^j]))<1e-11
    y,edited,ok,clip = [(z@o.T).argmax(-1) for z in (h,pure,feasible,clipped)]
    changed = y!=edited
    tgt = signal(x,ij,alt,t)
    full,partial = center(v@o.T),center(safe@o.T)
    def mean(a):
        return np.mean(a)
    q = dict(energy=mean(full**2),safePower=mean(partial**2),
             neg=mean(pure<0),blocked=mean((safe==0)&(abs(v)>1e-12)),
             active=mean(abs(v)>1e-12),change=mean(changed),safeChange=mean(ok!=y),
             clipChange=mean(clip!=y),safeSame=mean(changed&(ok==edited)),
             clipSame=mean(changed&(clip==edited)),signed=mean(tgt*full),
             safeSigned=mean(tgt*partial),clipSigned=mean(tgt*(diff(h-clipped)@o.T)/8))
    if t==8:
        state = np.maximum(shape(w,x,ij,alt,t),0)
        held = state[-1]-diff(state)
        base = (h[-1]-d)@o.T
        pred = np.maximum(np.maximum(held,0)@r.T+x[:,9,None]*a,0)@o.T
        true = y[-1]
        improve = (pred.argmax(1)==true).astype(float)-(base.argmax(1)==true)
        q['clipHistoryGain']=mean(improve)
        q['clipHistoryWrong']=mean(improve*(true!=answer(x)))
        q['wrong']=mean(true!=answer(x))
    return q


def run(dev):
    seed = 1937890 if dev else 1931000
    x = sample(seed,8192)
    print('feasibility',seed,digest(*x))
    for t in (8,9):
        rows=[]
        for i in range(2 if dev else FIT):
            if dev:
                with np.load(SAVE/f'd{i}.npz') as src:
                    w = unpack(src['N4096'][0],16,10)
            else:
                w = weights(i,'N4096')
            q = inspect(w,x,t)
            if i==0:
                print('constraint columns',*q)
            stamp(f'constraint {i} {t+1}',q.values())
            rows.append(q)
        b=Results(len(rows))
        get=lambda key:np.array([r[key] for r in rows])
        for key in rows[0]:
            b.report(f'physical.{t+1}.{key}',get(key))
        for key,den in (('safePower','energy'),('safeSame','change'),('clipSame','change'),
                        ('blocked','active'),('safeSigned','signed'),('clipSigned','signed')):
            bound = dict(safePower=.30,clipSame=.20).get(key)
            b.ratio(f'physical.{t+1}.{key}Ratio',get(key),get(den),bound,key=='safePower')
        if t==8:
            b.ratio('physical.9.clipHistoryR',get('clipHistoryWrong'),get('wrong'))


if __name__=='__main__':
    run('dev' in sys.argv)
