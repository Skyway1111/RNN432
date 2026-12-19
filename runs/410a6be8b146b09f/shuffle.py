"""Supplemental (pre-score) forecast of teacher-frequency controls."""
import sys

import numpy as np
from az import field, teachers, zoo
from collect import N, ROOT, SEED, digest
from forecast import FSEED, R, panel
from stats import agree,cosine,power
from train import GRID


def predicted_gate(live, f, y):
    ids = 3*y['P']+y['Q']
    design = np.eye(9)[ids]
    counts = design.T @ live
    on = design.T @ (live & f)
    theta = on/np.maximum(1,counts)
    p = counts/len(live)
    lam = (1-(1-p)**1024)/np.maximum(1e-12,1024*p)
    return theta[ids]+lam[ids]*(f-theta[ids])


def moment(w, sample, arm, check=False):
    x,y = sample
    a,r,o = w
    h,probs = field.states(w,x)
    f = abs(h[2] @ r.T)<abs(x[:, 2:]*a)
    live = h[3]>0
    center = -probs
    center[np.arange(len(x)),y['P']] += 1
    std = np.array(field.minibatch(w,x,h,center))
    if arm[0]=='S':
        frequency = predicted_gate(live,f,y)
    else:
        frequency = (f & live).sum()/max(1,live.sum())
    if arm[1]=='-':
        frequency = 1-frequency
    last = live*(center @ o - (1-frequency)*(o[y['P']]-o[y['Q']]))
    first = (last @ r)*(h[2]>0)
    actual = (last.T @ h[2]+first.T @ h[1]).ravel()/len(x)
    std[1,R] += actual**2 - std[0,R]**2
    std[0,R] = actual
    if check:
        assert np.min(std[1]) >= -1e-18
    return std


def pred(p,seed=FSEED):
    w = field.unpack(p,4,3)
    times = [t for t in GRID if 0<t<=1024]
    data = {}
    for arm in ('S+','S-','C+','C-'):
        def at(model,j):
            return moment(model,panel(seed+j),arm)
        trajectory = field.evolve(w,times,teachers.schedule(4,1024),at)
        data[arm] = np.vstack([p,trajectory])
    return data


def pilot():
    from scipy.stats import binom
    q = np.array([1e-5,.01,.1,.5,1])
    k = np.arange(1024)
    brute = binom.pmf(k,1023,q[:,None]) @ (1/(1+k))
    np.testing.assert_allclose(brute,(1-(1-q)**1024)/(q*1024),atol=1e-11)
    p = zoo.flat(zoo.initialize(1,(4,3)))
    sample = panel(1649000)
    for arm in ('S+','C-'):
        moment(field.unpack(p,4,3),sample,arm,True)
    small = pred(p,1648000)
    assert all(np.isfinite(x).all() for x in small.values())
    print('binomial and development checks passed')


def report(a,f,sh,b):
    from edges import delta
    from signs import integrate
    print('\nShuffled S control, conditional forecast vs count-only C and unaltered H')
    s,h,c = ('S+','S-'),('P','H-'),('C+','C-')
    print('t proxy sign cosine relRMS qMAE')
    for t in (32,128,512,1024):
        y = delta(a,s,t)
        q = integrate(a['S+'][:,GRID.index(t)]).preference - integrate(a['S-'][:,GRID.index(t)]).preference
        fit = {}
        for key, model, pair in [('S',sh,s),('C',sh,c),('H',f,h)]:
            x = delta(model,pair,t)
            qa = [integrate(model[k][:,GRID.index(t)]).preference for k in pair]
            fit[key]=agree(x,y)
            print(t,key,*np.round([fit[key].mean(),cosine(x,y).mean(),
                  np.sqrt(power(x-y).sum()/power(y).sum()),abs(q-qa[0]+qa[1]).mean()],7))
        if t==512:
            b.line('S forecast sign',fit['S'])
            for key in ('C','H'):
                b.line('S signature advantage over '+key,fit['S']-fit[key])


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pilot()
    else:
        runs = [pred(zoo.flat(zoo.initialize(SEED+i,(4,3)))) for i in range(N)]
        out = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
        np.savez_compressed(ROOT/'shuffle.npz',**out)
        print('supplemental forecasts',digest(out))
