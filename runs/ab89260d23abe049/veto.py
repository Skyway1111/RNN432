"""Does one record-dependent signal prevent restoration, even after d is put back?"""
import sys

import numpy as np

from base import CACHE, archive, mat
from causal import ORDER, labels, score
from controls import boost, models, panel, stages
from forecast import rms


def select(w):
    """Top three susceptible receivers, largest negative drive per unit excess input."""
    sd = w.O[:8].std(0)
    top = np.argsort(-abs(w.a)*sd)[:3]
    weight = ((w.R[top]*np.maximum(w.a,0)).clip(max=0)*sd[top,None])**2
    assert np.any(w.a>0)
    source = np.where(w.a>0,weight.sum(0),-np.inf).argmax()
    gain = (weight[:,source].sum()/((sd[top]*w.a[top])**2).sum())**.5
    return source,top,gain


def probe(c,details=False):
    w,q = c.w,c.q
    j,r,gain = select(w)
    y = labels(c)
    orig = score(c,0,y)
    h = c.c[:,:,None]+ORDER*c.d[:,:,None]
    donor = h[:,0,:,j]-h[:,1,:,j]
    assert (donor<=1.e-12).all()
    p = q.p
    row = dict(j=j,gain=gain,D=p@orig.D(), G0=p@orig.g()[:,0], G1=p@orig.g()[:,1],
               active=p@(h[:,1,:,j]>0).mean(1), quiet=p@(h[:,0,:,j]==0).mean(1))
    tilts = [0,.5,.8,.9,.95,.98,.99,.995,1] if details else [0,1]
    other = np.setdiff1d(np.arange(16),r)
    # Rotate over all thirteen remaining receivers so each gets the same donor cost.
    masks = [('gate',r),('all',np.arange(16))]
    for arm in ['Z','P','M','C','A']:
        v = c if arm=='Z' else boost(c,arm)
        h1 = v.c[:,1,None]+ORDER[0]*(v.d[:,1,None])
        pre = mat(h1,w.R)[:,:,None] + c.ends[:,None,:,None]*w.a
        delta = donor[:,:,None,None]*w.R[:,j]
        clean = pre.clip(0.)
        z = mat(clean,w.O)
        raw_margin = z[np.arange(len(p)),:,:,q.a]-z[np.arange(len(p)),:,:,q.b]
        G = (raw_margin[:,0,1]-raw_margin[:,0,0]-raw_margin[:,1,1]+raw_margin[:,1,0])/2
        row[arm+'0'] = p@G
        if arm=='Z':
            assert np.allclose(orig.g()[:,1],G)
        restored = (pre+delta).clip(0.)-clean
        effect = (restored[:,0,1]-restored[:,0,0]-restored[:,1,1]+restored[:,1,0])/2
        unit = p@(effect*q.read(w))
        row[arm+'sham'] = p@G + 3*unit[other].mean()
        if details:
            assert np.allclose(3*unit[other].mean(),
                               np.mean([unit[np.roll(other,a)[:3]].sum() for a in range(13)]))
        for tag,ids in masks:
            row[arm+tag] = p@G + unit[ids].sum()
        for level in (tilts if arm in ('P','Z') else [1]):
            inside = (pre[...,r]+level*delta[...,r]).clip(0.)
            trial = z+mat(inside-clean[...,r],w.O[:,r])
            a = np.arange(len(p))
            f = trial[a,:,:,q.a]-trial[a,:,:,q.b]
            g = p@((f[:,0,1]-f[:,1,1]-f[:,0,0]+f[:,1,0])/2)
            strict = (trial>=np.take_along_axis(trial,y[:,1,:,:,None],axis=-1)).sum(-1)==1
            loss = p@(orig.correct[:,1].mean(1)-strict.mean(1))
            if details and arm in ('P','Z'):
                key = arm+f'{level:.3f}'
                row[key+'G'] = g
                row[key+'open'] = p@(inside[:,:,0]>0).mean((1,2))
            if level==1:
                assert np.isclose(g,row[arm+'gate'],rtol=1e-9,atol=1.e-10)
                row[arm+'L'],row[arm+'H'] = loss
                row[arm+'X'] = p@(trial.argmax(-1)!=orig.win[:,1]).mean((1,2))
        row[arm+'open'] = p@(pre[:,:,0,r]>0).mean((1,2))
    return row


def main(smoke):
    arms = archive()
    qs = [panel(s,256 if smoke else 4096,8) for s in ((936011,) if smoke else (936202,936203))]
    plain,extra,names = [],[],[]
    for name,w in models(arms,smoke):
        scales = rms(w)
        detail = not name.isnumeric()
        result = [probe(stages(w,q,scales)[0],detail) for q in qs]
        if detail:
            extra.append([[*r.values()] for r in result])
            extended = list(result[0])
        else:
            basic = list(result[0])
        keys = [k for k in result[0] if '.' not in k]
        plain.append([[r[k] for k in keys] for r in result])
        names.append(name)
        if smoke:
            s = result[0]
            print(name,select(w),'P M Zgate Pgate Mgate Cgate Psham minus natural G1 / D',
                  *(round((s[b]-s['G1'])/s['D'],4) for b in ['P0','M0','Zgate','Pgate','Mgate','Cgate','Psham']))
    assert basic==keys and np.isfinite(plain).all() and np.isfinite(extra).all()
    if not smoke:
        print('Veto',np.shape(plain), np.shape(extra))
        np.savez_compressed(CACHE/'veto.npz',models=names,fields=keys,data=plain,extra=extra,keys=extended)


if __name__=='__main__':
    main('--smoke' in sys.argv)
