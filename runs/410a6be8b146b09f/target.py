"""Switch four recurrent edges, choosing against both starting force and forecast size."""
from copy import deepcopy
from functools import cache
from itertools import combinations
import sys

import numpy as np
import torch
import torch.nn.functional as nn

from az import field, teachers, zoo
from collect import N, ROOT, SEED, digest, load
from forecast import FSEED, R, moment, panel
from signs import batch, integrate
from stats import agree, power
import train

END = 512
AT = train.GRID.index(END)


@cache
def candidates():
    ids = np.array(list(combinations(range(16),4)))
    bits = np.sum(1<<ids,1)
    i,j = np.nonzero((bits[:,None] & bits[None,:])==0)
    return ids,i,j


def choose(d, f0, f):
    ids,i,j = candidates()
    movement,force = [power(v[ids]) for v in (d,f0)]
    score = (f*d)[ids].sum(1)
    ok = (movement[i]<=movement[j]) & (force[i]<=force[j])
    a,b = i[ok],j[ok]
    for cutoff in (.95,.90,.80,0.):
        keep = (movement[a]>=cutoff**2*movement[b]) & (force[a]>=cutoff**2*force[b])
        if keep.any():
            left,right = a[keep],b[keep]
            ix = np.argmax(score[left]-score[right])
            win = [left[ix],right[ix]]
            masks = np.zeros((2,16),dtype=bool)
            masks[np.arange(2)[:,None],ids[win]] = True
            return masks,score[win],cutoff


def trajectory(p,mask,seed):
    times = train.GRID[1:AT+1]
    pick = np.zeros(32,dtype=bool)
    pick[R] = mask
    def at(w,j):
        x = panel(seed+j)
        return np.where(pick,moment(w,x,'Q'),moment(w,x,'P'))
    return np.vstack([p,field.evolve(field.unpack(p,4,3),times,teachers.schedule(4,END),at)])


def plan(p,h,seed=FSEED):
    end = p[:,AT]
    f0 = integrate(p[:,0]).gradient[:,R]
    f = integrate(end).gradient[:,R]
    d = end[:,R]-h[:,AT,R]
    mask,score,cutoff = (np.array(v) for v in zip(*(choose(*x) for x in zip(d,f0,f))))
    assert (mask.sum(-1)==4).all() and not (mask[:,0]&mask[:,1]).any()
    static = np.repeat(end[:,None],2,axis=1)
    static[:,:,R] -= mask*d[:,None]
    dynamic = np.array([[trajectory(init,m,seed) for m in pair]
                        for init,pair in zip(p[:,0],mask)])
    return dict(mask=mask,linear=score,cutoff=cutoff,static=static,dynamic=dynamic,
                force=np.linalg.norm(mask*f0[:,None],axis=2),
                size=np.linalg.norm(mask*d[:,None],axis=2))


def train_pair(seed, mask, end=END):
    torch_mask = torch.from_numpy(mask.reshape(2,4,4))
    data = train.rng(seed+1000000)
    net = zoo.initialize(seed,(4,3))
    states = {k:(deepcopy(net),None,None) for k in range(2)}
    opt = train.PackedAdamW(states,4)
    saved = [opt.w.numpy().copy()]
    for t in range(end):
        x = torch.randn(train.B,3,generator=data)
        y = batch(x)
        for k,(net,_,_) in states.items():
            _,h = net[0](x[...,None])
            z = net[1](h[0])
            a,r,o = net.parameters()
            a.grad,pr,o.grad = torch.autograd.grad(nn.cross_entropy(z,y['P']),(a,r,o),
                                                  retain_graph=True)
            qr, = torch.autograd.grad(nn.cross_entropy(z,y['Q']),r)
            r.grad = torch.where(torch_mask[k], qr, pr)
        opt.step(2,t)
        if t+1 in train.GRID:
            saved.append(opt.w.numpy().copy())
    return np.stack(saved,axis=1)


def pilot():
    import time
    p = np.stack([zoo.flat(zoo.initialize(1,(4,3)))]*(AT+1))
    h = p.copy()
    h[-1,R] += np.linspace(-.04,.05,16)
    out = plan(p[None],h[None],1647850)
    print('pilot matched',out['cutoff'])
    true = train.run(1,(4,3),dict.fromkeys(('P','H-','G+'),128))
    mask = np.array([[False]*16,[True]*16])
    same = train_pair(1,mask,128)
    for i,k in enumerate(('P','H-')):
        np.testing.assert_array_equal(same[i],true[k])
    start = time.process_time()
    small = train_pair(1,out['mask'][0])
    assert np.isfinite(small).all()
    print('P/H- exact to 128, t512 CPU',time.process_time()-start)


def report(a,pred,obs,b):
    print('\nExploratory matched four-edge edit. X higher predicted impact with smaller dose than Y.')
    print('thresholds',np.unique(pred['cutoff'],return_counts=True))
    p = a['P'][:,AT]
    fit = pred['dynamic'][:,:,AT]
    y = obs['edited'][:,:,AT]
    m = pred['mask']
    ref = integrate(y)
    static,dynamic = integrate(pred['static']),integrate(fit)
    def diff(x):
        return x[:,1]-x[:,0]
    for key in ('force','size'):
        v = pred[key]
        assert (v[:,1]>=v[:,0]-1e-14).all()
        print('smaller/larger ratio min/median/max',key,
              *np.quantile(v[:,0]/v[:,1],[0,.5,1]))
    b.line('α(Y)−α(X)',diff(ref.score))
    b.line('fraction α(Y)>α(X)',(diff(ref.score)>0).astype(float))
    b.line('q(Y)−q(X)',diff(ref.preference))
    b.line('P accuracy Y−X',diff(ref.accuracy[:,:,0]))
    b.line('choice gap Y−X',diff(ref.accuracy[:,:,0]-ref.accuracy[:,:,1]))
    for label,u in [('linear',-diff(pred['linear'])),('static',diff(static.score)),
                    ('dynamic',diff(dynamic.score))]:
        b.line(label+' predicted α(Y)−α(X)',u)
        b.line(label+' absolute α error',abs(u-diff(ref.score)))
        b.line(label+' correct sign',.5+.5*np.sign(u)*np.sign(diff(ref.score)))
    b.line('dynamic q MAE',abs(diff(dynamic.preference)-diff(ref.preference)))
    b.line('static q MAE',abs(diff(static.preference)-diff(ref.preference)))
    b.line('zero α MAE',abs(diff(ref.score)))
    rf = diff(fit)[:,R]
    ra = diff(y)[:,R]
    b.line('dynamic signed R contrast',agree(rf,ra))
    unedited = ~m.any(1)
    w = np.sign(rf)*np.sign(ra)
    b.line('dynamic R unedited half',.5+.5*w[unedited].reshape(len(w),8).mean(1))
    b.line('dynamic R edited half',.5+.5*w[~unedited].reshape(len(w),8).mean(1))
    for label,keep in [('all',np.ones_like(m)),('direct',m)]:
        norm = np.linalg.norm((y[:,:,R]-p[:,None,R])*keep,axis=2)
        b.line(label+' observed R distance X',norm[:,0])
        b.line(label+' observed R distance Y',norm[:,1])
        b.line(label+' observed R Y−X',diff(norm))
    print('seed X/Y indices (row-major zero-based), linear, dynamic, observed α gap, q gap')
    for i,(x,z) in enumerate(m):
        ij = [','.join(map(str,np.flatnonzero(q))) for q in (x,z)]
        print(SEED+i,*ij,*np.round([-diff(pred['linear'])[i],diff(dynamic.score)[i],
                         diff(ref.score)[i],diff(ref.preference)[i]],8))


if __name__=='__main__':
    torch.set_num_threads(1)
    action = sys.argv[1]
    if action=='pilot':
        pilot()
    elif action=='freeze':
        obj = load('forecast')
        out = plan(obj['P'],obj['H-'])
        np.savez_compressed(ROOT/'targets.npz',**out)
        print('masks',digest({'mask':out['mask']}),'predictions',digest(out),flush=True)
        print('tolerances',np.unique(out['cutoff'],return_counts=True))
    elif action=='train':
        masks = load('targets')['mask']
        out = dict(edited=np.stack([train_pair(SEED+i,m) for i,m in enumerate(masks)]))
        assert len(masks)==N and np.isfinite(out['edited']).all()
        np.savez_compressed(ROOT/'edited.npz',**out)
        print('edited bytes',digest(out))
    elif action=='replay':
        obj = load('edited')['edited']
        np.testing.assert_array_equal(train_pair(SEED,load('targets')['mask'][0]),obj[0])
        print('targeted first seed replay exact')
