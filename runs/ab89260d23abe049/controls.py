"""Stronger controls on new histories, plus feasible restoration of the lost orientation."""
from copy import copy
import sys

import numpy as np

from base import CACHE, Cases, NAMES, STARTS, archive, net, run, zoo
from causal import ORDER, effect, labels, score
from forecast import Cut, cuts, divide, dot, rms


def panel(seed,n,k):
    q = Cases(seed,n,k)
    if k==8:
        q.low,q.high = [np.pad(x, ((0,0),(2,0)),constant_values=np.nan) for x in [q.low,q.high]]
    return q


def stages(w,q,scales):
    if q.x.shape[-1]==6:
        return list(cuts(w,q,scales))
    return [Cut(w,q,2,run(w,q.x),scales[-1])]


def models(arms,smoke=False):
    for name in NAMES:
        yield name,zoo(name)
    for t in [65536,131072]:
        yield f's2_{t}',zoo('s2',t)
    for s in ([813000] if smoke else STARTS):
        yield str(s),net(arms,'N64',s)


def match(c, importance):
    """Scale a static coordinate preference, saturating each damping at one."""
    ok = np.stack([c.w.a<0,c.w.a>0])
    w = np.where(ok, np.maximum(importance,1e-6),0.)
    sq = (c.d/c.scale)**2
    cap = np.zeros_like(sq)
    remaining = c.radius2
    for _ in range(17):
        factor = np.sqrt(divide(remaining,dot(sq,w**2)))
        frac = factor[...,None]*w
        fill = frac>1
        if not fill.any():
            break
        cap[fill] = 1
        w = np.where(fill,0,w)
        remaining = (c.radius2-dot(sq,cap)).clip(0.)
    e = c.d * (cap+frac)
    np.testing.assert_allclose(dot(e/c.scale,e/c.scale),c.radius2,rtol=1.e-9,atol=1.e-10)
    assert (abs(e)<=abs(c.d)+1.e-11).all()
    return e


def calibration(c):
    p = c.q.p
    return divide(np.einsum('n,nbi,nbi->bi',p,c.d,c.e),
                  np.einsum('n,nbi,nbi->bi',p,c.d,c.d))


def mimics(c,fit):
    yield 'T',c.e
    yield 'S',match(c,1.)
    yield 'W',match(c,abs(c.w.a)*c.w.O[:c.q.x.shape[-1]].std(0))
    yield 'F',match(c,fit)
    yield 'Q',match(c,np.roll(divide(c.e,c.d),1,axis=0))


def boost(c,arm):
    """A transfer costs 2|f| on one order. M swaps the recipient order. C moves both."""
    u = copy(c)
    f = c.e[:,::-1]
    u.c = c.c + abs(f)*(np.sqrt(2) if arm=='C' else 1)
    u.d = c.d+{'P':1, 'M':-1, 'C':0, 'A':0}[arm]*f
    orig = c.c[:,:,None]+ORDER*c.d[:,:,None]
    changed = u.c[:,:,None]+ORDER*u.d[:,:,None]
    axes = 1 if arm=='P' else (1,2)
    assert (changed>=orig.min(axes,keepdims=True)-1e-11).all()
    assert (changed<=orig.max(axes,keepdims=True)+1e-11).all()
    if arm!='A':
        np.testing.assert_allclose(((changed-orig)**2).sum(2),4*f*f,rtol=1.e-10,atol=1.e-10)
    return u


def test(c,fit):
    y = labels(c)
    raw = score(c,0,y)
    p = c.q.p
    row = dict(D=p@raw.D(),six=p@raw.six())
    target = None
    def save(arm,tested,shift):
        nonlocal target
        o = effect(y,raw,score(tested,shift,y))
        if arm=='T':
            target = o['E']
        for k in ['E','a0','a1','strict','old','both','L00','L10','X11']:
            row[arm+k] = p@o[k]
        row[arm+'err'] = p@(target-o['E'])**2
    for short,e in mimics(c,fit):
        save(short,c,e)
    for arm in 'PMCA':
        save(arm,boost(c,arm),0.)
    return row


def main(smoke):
    arms = archive()
    for k in (6,8):
        qs = [panel(s,128 if smoke else 4096,k) for s in
              ((936009,936010) if smoke else (936200,936201) if k==6 else (936202,936203))]
        dev = panel(936204+(k==8), 256 if smoke else 4096,k)
        rows,names = [],[]
        for name,w in models(arms,smoke):
            scales = rms(w)
            fit = list(map(calibration,stages(w,dev,scales)))
            block = [[test(c,f) for c,f in zip(stages(w,q,scales),fit)] for q in qs]
            names.append(name)
            fields = list(block[0][0])
            data = np.array([[[*r.values()] for r in part] for part in block])
            rows.append(data)
            if smoke:
                v = dict(zip(fields,data.mean((0,1))))
                print(k,name,'T S W F Q P M C A /D',*(f"{v[a+'E']/v['D']:.3f}" for a in 'TSWFQPMCA'))
        if not smoke:
            assert np.isfinite(rows).all()
            print('Stronger shams k',k,np.shape(rows))
            np.savez_compressed(CACHE/f'controls{k}.npz',fields=fields,models=names,data=rows)


if __name__=='__main__':
    main('--smoke' in sys.argv)
