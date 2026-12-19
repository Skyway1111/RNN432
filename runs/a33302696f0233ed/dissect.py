"""Where does the probability-only forecast diverge from joint learning?"""
import sys

import numpy as np

from archive import fingerprint, load, SEEDS
from base import data, digest, log, OBS, PILOT, R, ROOT
from press import DOSES, NAMES, train
from score import center, logits, logpart, panel, rows, softmax


def measure(a, b):
    dot = (a*b).sum()
    return np.array([np.linalg.norm(a)/np.linalg.norm(b), dot/(np.linalg.norm(a)*np.linalg.norm(b)),
                     1-((a-b)**2).sum()/(b*b).sum()])


def observed():
    t, o = load('trial'), load('pred')['M_O']-16
    a = t['Z'][:, :, R].astype(float)
    idx = np.arange(len(a))[:,None]
    a[idx, :, o] = t['N'][:, :, R][idx, :, o]
    c, p, j = (t[k][:, :, R].astype(float)-a for k in 'CPJ')
    print('P vs C, J vs C, P+J vs C, P vs J. Each RMS ratio cosine and MSE gain.')
    for m, stamp in enumerate(OBS[1:], 1):
        print(stamp, np.hstack([measure(u[:,m],v[:,m]) for u,v in
                                [(p,c),(j,c),(p+j,c),(p,j)]]).round(5))


FILE = ROOT/'pressure.npz'
PANELS = (1725400, 1725401)
ARMS = (*NAMES, 'A', 'sum')


def feedback(b):
    shadow = b['base'][:,-1].astype(float)
    raw = b['w'].astype(float)
    acute = np.broadcast_to(shadow[:, None], raw[:, :, 0].shape).copy()
    acute[:, :, b['o']] = raw[:,:,0,b['o']]
    assert np.all(acute[:,:,None,b['o']] == raw[:,:,:,b['o']])
    endpoint_sum = raw[:,:,1]+raw[:,:,2]-acute
    allw = np.concatenate((raw, acute[:,:,None], endpoint_sum[:,:,None]), axis=2)
    return allw, allw-acute[:,:,None]


def compact(full):
    """Keep final weights, per-start error energies through time, and full replay fingerprints."""
    errors = []
    hashes = []
    for idx in range(len(full['w'])):
        b = {k: v[idx] for k, v in full.items()}
        hashes.append(digest(b['w'], b['base'], b['o']))
        y = feedback(b)[1][..., R]
        errors.append(((y-y[:,:,:1])**2).sum(-1))
    return dict(w=full['w'][:,-1:], base=full['base'][:,-1:], o=full['o'],
                errors=np.array(errors), hashes=np.array(hashes))


def assess(b, seed):
    x, n, z = panel(seed)
    j = np.arange(len(z))
    stock = center(logits(b['base'][-1,1], x))
    p = softmax(stock, axis=1)
    lp = logpart(stock)
    top = stock.argmax(1)
    models, _ = feedback(b)
    effects = np.empty((len(DOSES), len(ARMS), 9))
    for s, current in enumerate(models[-1]):
        true = logits(current[0], x).argmax(1)
        for k, w in enumerate(current):
            u = center(logits(w, x))
            delta = u-stock
            den = logpart(u)-lp
            choice = u.argmax(1)
            effects[s,k] = [(delta[j,n]-delta[j,z]).mean(), (den-delta[j,z]).mean(),
                            (choice==n).mean()-(top==n).mean(), (choice==z).mean()-(top==z).mean(),
                            (choice!=top).mean(), (den-rows(p,delta)).mean(),
                            (choice!=true).mean(),
                            ((choice==top) & (choice!=true)).mean(),
                            ((choice==true) & (choice!=top)).mean()]
    return effects


def collect(b):
    out = []
    for i in range(len(b['w'])):
        state = {k: arr[i] for k, arr in b.items()}
        out.append([assess(state, p) for p in PANELS])
    return np.array(out)


def report(b, effects):
    rng = np.random.default_rng(1725500)
    n = len(b['w'])
    idx = rng.integers(n, size=(20000,n))
    counts = np.bincount((idx+np.arange(len(idx))[:,None]*n).ravel(), minlength=n*len(idx))
    mass = counts.reshape(-1, n)/n
    data = effects.mean(1)
    y = np.stack([feedback({k: arr[i] for k,arr in b.items()})[1][...,R] for i in range(n)])
    print('Diagnostic of P,J. +8000. 95% 20000 paired starts PCG64 1725500', n, 'starts.')
    print('Dose arm Δα ΔCE_Z ΔaccN ΔaccZ change KL disagreeC insteadZ insteadC, '
          'free R vs C RMS ratio cosine MSE gain')

    def ci(key, a, den, bound=None, less=False):
        num = np.r_[a.mean(), mass @ a]
        if isinstance(den, tuple):
            base = np.sqrt(np.prod([np.r_[d.mean(), mass @ d] for d in den], axis=0))
        else:
            base = np.r_[den.mean(), mass @ den]
        dist = num/base
        lo, hi = np.quantile(dist[1:], [.025,.975])
        suffix = ''
        if bound is not None:
            ok = hi < bound if less else lo > bound
            suffix = (' <' if less else ' >')+str(bound)+(' PASS' if ok else ' FAIL')
        print(f'{key:38} {dist[0]: .7f} [{lo:.7f},{hi:.7f}]'+suffix)
    for i, scale in enumerate(DOSES):
        v = data[:,i]
        last = y[:,-1,i]
        c = last[:,0]
        for h, k in enumerate(ARMS):
            m = measure(last[:,h], c) if k != 'A' else (0., np.nan, 0.)
            print(scale, k, *(f'{a:.7f}' for a in (*v[:,h].mean(0), *m)))
        def loss(k):
            return v[:,ARMS.index(k),5]
        def movement(k):
            return last[:,ARMS.index(k)]
        def err(k):
            return ((movement(k)-c)**2).sum(1)
        csq = (c*c).sum(1)
        for k in ('F','F0','L','M','V','P','J','C'):
            test = {'F':.20,'L':.35}.get(k)
            ci(k+' KL / A', loss(k), loss('A'), test, True)
            if k != 'C':
                a = movement(k)
                req = .55 if k == 'F' else .75 if k == 'L' and scale < 1 else None
                ci(k+' R free cosine vs C', (a*c).sum(1), (csq,(a*a).sum(1)), req)
                ci(k+' R MSE gain vs zero', csq-err(k), csq)
        ci('P minus F KL / A', loss('P')-loss('F'), loss('A'), .10)
        ci('MSE free gain L vs sum', err('sum')-err('L'), err('sum'), 0 if scale == 1 else None)
        print('KL/A within-start percentiles 10,50,90,99,max; count >1; KL of largest 5 as share; '
              'pooled ratio excluding those five')
        for key in ('L','P','J','C','F','F0','sum'):
            kl = loss(key)
            keep = np.argsort(kl)[:-5] if n > 5 else np.arange(n)
            ratios = kl/loss('A')
            print(key, *(f'{a:.6f}' for a in np.quantile(ratios,[.1,.5,.9,.99,1.])),
                  (ratios>1).sum(), 1-kl[keep].sum()/kl.sum(), kl[keep].sum()/loss('A')[keep].sum())
        print('time R relative MSE vs C for', *ARMS)
        for j,t in enumerate(OBS[1:],1):
            energy = b['errors'][:,j,i].sum(0)
            gains = energy/energy[ARMS.index('A')]
            print(t, *(f'{a:.6f}' for a in gains))
        for num, s in enumerate(PANELS):
            z = effects[:,num,i,:,5].mean(0)
            print('panel', s, 'F and L ratios', *(z[ARMS.index(k)]/z[ARMS.index('A')] for k in ('F','L')))


def main(mode):
    dev = mode == 'dev'
    seeds = range(PILOT, PILOT+2) if dev else SEEDS
    if mode == 'audit':
        with np.load(FILE) as p:
            data_ = dict(p)
        state = {k: data_.pop(k) for k in ('fork', 'rg')}
        b = data_
    else:
        b = compact(load('pressure', seeds))
        state = data('fork', seeds[0])
        if not dev:
            print('pressure digest', fingerprint('pressure'))
            if not FILE.exists():
                np.savez_compressed(FILE, **b, **state)
            else:
                with np.load(FILE) as p:
                    for k in b:
                        np.testing.assert_array_equal(b[k], p[k])
    replay = train(seeds[0], state, b['o'][0], True)
    for key, v in compact({k:a[None] for k,a in replay.items()}).items():
        np.testing.assert_array_equal(v[0], b[key][0])
    log('all pressure arms replay exactly', digest(*replay.values()))
    effects = collect(b)
    print('pressure panel digest', digest(effects))
    report(b,effects)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv)>1 else 'summary'
    if mode == 'old':
        observed()
    else:
        main(mode)
