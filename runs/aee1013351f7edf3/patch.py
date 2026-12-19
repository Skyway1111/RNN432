"""Exploratory recovery test. Select 16 edges at the fork and transplant only their changes."""
from hashlib import sha256
import sys

import numpy as np

from exchange import CACHE, CUT, KEYS, ROOT, SEED, ranks
from panel import change_s, data, forward


def recurrent(w, x, c):
    """Gradient of mean(c dot z) with respect to the shared recurrent matrix."""
    wi, wh, wo = w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)
    h = [np.maximum(x[:, :1]*wi, 0)]
    for j in range(1, 10):
        h.append(np.maximum(h[-1] @ wh.T + x[:,j:j+1]*wi, 0))
    back = c @ wo
    g = np.zeros_like(wh)
    for j in range(9, 0, -1):
        back *= h[j]>0
        g += back.T @ h[j-1]
        back = back @ wh
    return g.ravel()/len(x)


def design(x):
    # F for restoration, G for mirror, D for the fixed-rank response.
    ix, v = ranks(x)
    f, g = np.zeros_like(x), np.zeros_like(x)
    np.put_along_axis(f, ix, np.array([0.,1.,0.])-v, 1)
    np.put_along_axis(g, ix, v[:,::-1]-v, 1)
    d = []
    i = np.arange(len(x))
    for j, (u,a,b) in enumerate(zip(*change_s(x,ix))):
        c = np.zeros_like(x)
        c[i,a] = -.5 if j<2 else .5
        c[i,b] = -c[i,a]
        d.append((u,c))
    return [(x,f)], [(x,g)], d


def gradients(w, task):
    return sum(recurrent(w,x,c) for x,c in task)


def value(w, task):
    return sum((forward(w,x)*c).sum()/len(x) for x,c in task)


def predict(states):
    design0 = design(data(875104,16384))
    rows = []
    for state in states:
        w, _, v = state.astype(float)
        scale = np.sqrt(v[16:272]/(1-.999**CUT))+1e-8
        f, g, d = [gradients(w,t) for t in design0]
        rows.append([f/scale, g/scale, f, d])
    out = np.asarray(rows)
    assert np.isfinite(out).all()
    print('E fork predicted recurrent directions and gradients',out.shape,'sha256',sha256(out.tobytes()).hexdigest())
    return out


def trial(w, alternate, s, gradient, task, rng):
    ranked = np.argsort(gradient*s)
    top, bottom = ranked[-16:],ranked[:16]
    direction = np.argsort(abs(s))[-16:]
    delta = (alternate-w)[16:272]
    dose = np.linalg.norm(delta[top])
    assert dose > 0
    signs = rng.permutation(np.repeat([-1.,1.],8))
    base = value(w, task)
    def edit(ix, scale=1.):
        edited = w.copy()
        edited[16+ix] += delta[ix]*scale
        if ix is not bottom:
            assert abs(np.linalg.norm(edited-w)-dose)<1e-12
        return value(edited, task)-base
    same = .5+.5*np.sign(s)*np.sign(delta)
    sham = (edit(top,signs)+edit(top,-signs))/2
    directed = edit(direction, dose/np.linalg.norm(delta[direction]))
    return [edit(top),sham,directed,edit(bottom),value(alternate,task)-base,
            same[top].mean(),same.mean(),dose,len(np.intersect1d(direction,top))]


def assess(weights, pred):
    rng = np.random.default_rng(875106)
    f, _, d = design(data(875105,8192))
    def arm(a,t):
        return weights[:,KEYS.index((a,CUT+t))].astype(float)
    out = []
    for dt in (16,256):
        for k, (a, task) in enumerate([('U', f),('V', d)]):
            out.append([trial(w,v,p[k],p[k+2],task,rng) for w,v,p in zip(arm('E',dt),arm(a,dt),pred,strict=True)])
    return np.asarray(out)


def report(results):
    from report import line
    for (dt, label), arr in zip([(16,'U→F'),(16,'V→D'),(256,'U→F'),(256,'V→D')],results,strict=True):
        print('Patch',label,'+',dt)
        top, sham, direction, low, full, hit, baseline, dose, overlap = arr.T
        for name, x in [('selected',top), ('sign sham',sham), ('direction only',direction),
                        ('selected − sham', top-sham),('selected − direction', top-direction),
                        ('bottom',low), ('full change', full), ('sign hit',hit), ('sign hit all Wh',baseline),
                        ('norm',dose), ('# overlap vs direction',overlap)]:
            test = dt==16 and (name in ('selected','selected − sham','selected − direction') or
                               (name=='bottom' and label=='V→D'))
            line(name,x,0. if test else None,upper=(name=='bottom'))


def smoke():
    import torch
    from az.zoo import initialize, flat
    from fit import logits, setup
    setup()
    model = initialize(0).double()
    w = flat(model)
    errors = []
    for task in design(data(875094, 256)):
        model.zero_grad()
        v = sum((logits(model,torch.tensor(x))*torch.tensor(c)).sum()/len(x) for x,c in task)
        v.backward()
        errors.append(abs(model[0].weight_hh_l0.grad.numpy().ravel()-gradients(w,task)).max())
        assert abs(v.item()-value(w,task))<1e-14
    assert max(errors)<1e-13
    print('Patch gradients vs autograd F,G,D',*errors)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode=='smoke':
        smoke()
    elif mode=='freeze':
        states = []
        for i in range(int(sys.argv[2])):
            with np.load(CACHE / f'train{SEED+i}.npz') as raw:
                states.append(raw['state'])
        np.save(CACHE/'selection.npy',predict(states))
    else:
        with np.load(ROOT/'weights.npz') as raw:
            pred = predict(raw['state'])
            if mode=='test':
                np.testing.assert_array_equal(pred,np.load(CACHE/'selection.npy'))
            rows = assess(raw['weights'],pred)
        if mode=='test':
            np.savez_compressed(ROOT/'patch.npz',selection=pred,outcomes=rows)
        else:
            with np.load(ROOT/'patch.npz') as saved:
                np.testing.assert_allclose(pred,saved['selection'],atol=1e-10)
                np.testing.assert_allclose(rows,saved['outcomes'],atol=1e-10)
        report(rows)
