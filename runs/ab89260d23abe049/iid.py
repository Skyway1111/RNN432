"""One intervention opportunity on a completely iid trajectory. No suffix selection."""
from types import SimpleNamespace
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from base import CACHE, archive, mat, order, run, step
from controls import match, models
from forecast import CALIBRATION, divide, dot, rms


def draw(seed,n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,10))
    times = rng.integers(6,9,n)
    y = x.argsort(axis=-1)[:,-2]
    pair,a,b,m,s = order(x[:,:6])
    L = x[:,6:]<s[:,None]
    H = x[:,6:]>m[:,None]
    old = (y==a)|(y==b)
    for t in (6,7,8):
        rows = times==t
        j = t-6
        eligible = L[:,j]|H[:,j]
        u = rng.random(n)
        alt = np.where(L[:,j], -ndtri(u*ndtr(-m)),
                       np.where(H[:,j], ndtri(u*ndtr(s)), x[:,t]))
        show = L[:,np.arange(3)[np.arange(3)!=j]].all(1)
        masks = dict(all=rows, eligible=eligible, old=eligible & old, other=eligible & ~old,
                     LL=show&L[:,j]&L[:,3], LH=show&L[:,j]&H[:,3],
                     HL=show&H[:,j]&L[:,3], HH=show&H[:,j]&H[:,3],
                     middle=eligible & ~old & ~H.any(1), passed=eligible & (H.sum(1)>=2),
                     one=eligible & (H.sum(1)==1))
        assert np.array_equal(masks['middle']|masks['passed'],masks['other'])
        binary = np.stack([v[rows] for v in masks.values()],1)
        yield t,x[rows],pair[rows],y[rows],a[rows],alt[rows],H[rows,j],binary,list(masks)


def metrics(w,blocks):
    out = None
    scales = rms(w)
    for t,x,pair,y,a,alt,hi,groups,events in blocks:
        scale = scales[t-6]
        h = run(w,pair)
        for value in x[:,6:t].T:
            h = step(w,h,value[:,None])
        candidates = np.sort(np.stack([x[:,t],alt],1),1)
        fork = step(w,h[:,None],candidates[:,:,None])
        d = (fork[:,:,0]-fork[:,:,1])*.5
        e = d-np.sign(d)*abs(d).min(1,keepdims=True)
        radius = dot(e/scale,e/scale)
        prop = np.sqrt(divide(radius,dot(d/scale,d/scale)))
        clone = SimpleNamespace(d=d,scale=scale,radius2=radius,w=w)
        weight = match(clone, abs(w.a)*w.O[:6].std(0))
        row = np.arange(len(x))
        active = hi.astype(int)
        actual = fork[row,active,0]
        assert np.allclose(actual,step(w,h[:,0],x[:,t]))
        # Outlier score calibrated once from ordinary, unedited activations.
        cal = run(w,CALIBRATION[:,:t+1])/scale
        ctr = cal.mean(0)
        precis = np.linalg.inv(np.cov(cal.T)+1.e-5*np.eye(16))
        def distance(state):
            u = state/scale-ctr
            return dot(u@precis,u)
        high = np.quantile(distance(cal*scale),.99)
        def evaluate(state):
            for value in x[:,t+1:].T:
                state = step(w,state,value)
            return mat(state,w.O)
        z = evaluate(actual)
        win = z.argmax(1)
        base = (win==y).astype(float)
        result = dict(count=np.ones(len(x)),base=base,out=distance(actual)>high)
        for name,change in [('T',e),('U',d*prop[:,:,None]),('W',weight)]:
            state = actual-change[row,active]
            assert state.min()>=-1.e-12
            pred = evaluate(state.clip(0.)).argmax(1)
            result.update({name+'loss':base-(pred==y),name+'moves':win!=pred,
                           name+'out':distance(state)>high,
                           name+'toM':(win==y)&(pred==a)&(y!=a)})
        nums = groups.astype(float).T @ np.column_stack(list(result.values()))
        out = nums if out is None else out+nums
    return events,list(result),out


def main(smoke,repeat=False):
    arms = archive()
    tests = [list(draw(936012,2048))] if smoke else [list(draw(s,65536)) for s in ((936220,936221) if repeat else (936105,936106))]
    data,names = [],[]
    for name,w in models(arms,smoke):
        events,keys,vals = zip(*(metrics(w,qs) for qs in tests))
        data.append(vals)
        names.append(name)
    assert np.isfinite(data).all()
    print('iid',np.shape(data),'counts',np.array(data)[0,:,:,0].astype(int))
    if not smoke:
        np.savez_compressed(CACHE/('repeat.npz' if repeat else 'natural.npz'),fields=keys[0],events=events[0],models=names,data=data)


if __name__ == '__main__':
    main('--smoke' in sys.argv,'--repeat' in sys.argv)
