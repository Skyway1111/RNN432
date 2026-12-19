"""Paired estimates and checks for the equal-energy sign pair."""
from copy import deepcopy
import sys

import numpy as np
import torch

from archive import load, SEEDS, fingerprint
from base import data, digest, draw, generator, log, PILOT, restore, vector, zoo
from score import panel
from specific import design, evaluate, FILE, METRICS, NAMES, STREAM, TEST, trial

ORDER = (*NAMES, 'normMatch', 'normSwap')


def snapshot(seeds):
    forecast = load('swapplan', seeds)
    actual = load('swaprun', seeds)
    # Subtract stock in double precision so repeated copies cost almost nothing.
    stock = actual['stock']
    displacement = actual['w'].astype(float)-stock[:, :, None, None, :]
    assert np.array_equal(displacement+stock[:, :, None, None, :], actual['w'])
    return dict(**forecast, seed=np.asarray(seeds), stock=stock, gap=actual['gap'], disp=displacement)


def stats(d, results):
    n = len(results)
    rng = np.random.default_rng(1725300)
    q = rng.integers(n, size=(20000,n))
    mass = np.bincount((q+np.arange(len(q))[:,None]*n).ravel(), minlength=n*len(q))
    mass = mass.reshape(-1,n).astype(float)/n
    overlap = (d['ids'][:,0,0,:,None]==d['ids'][:,1,0,None,:]).sum((1,2))
    print('Specificity. Paired starts 20000 PCG64 1725300, pointwise 95% intervals.')
    print('max FP32 dose difference', d['gap'].max(), 'set overlap histogram 0..4',
          np.bincount(overlap, minlength=5), 'max analytic energy error',
          np.max(abs(d['qkl'][:,0,0]-d['qkl'][:,1,0])))

    def ci(key, val, den=None, threshold=None):
        v = np.r_[val.mean(), mass @ val]
        if den is not None:
            v /= np.r_[den.mean(), mass @ den]
        lo, hi = np.quantile(v[1:], [.025,.975])
        decision = '' if threshold is None else f' >{threshold:g} '+('PASS' if lo>threshold else 'FAIL')
        print(f'{key:41s} {v[0]: .7f} [{lo:.7f},{hi:.7f}]'+decision)
    v = results.mean(1)
    print('columns teacher dir release actual Δα ΔCEZ ΔCEN ΔaccZ ΔaccN change KL',
          'recover|change recoverErrors predicted Δα KL bothChoiceRecall')
    for t, name in enumerate('NZ'):
        for j, direction in enumerate('AB'):
            for k, key in enumerate(ORDER):
                row = v[:,t,j,k].mean(0)
                a = [*row[:7], row[8]/row[10], row[9]/row[11]]
                if k < len(NAMES):
                    a.extend([d['qa'][:,j,k].mean(), d['qkl'][:,j,k].mean(), row[12]/row[5]])
                print(name, direction, key, *(f'{x:.7f}' for x in a))
        def metric(key, title):
            return v[:, t, :, ORDER.index(key), METRICS.index(title)]
        base = metric('none','kl').mean(1)
        kl = metric('match','kl')
        change = metric('match','change')
        ci(name+' matched KL removed', base-kl.mean(1), base)
        for k in ('swap','common','grad','natural','gram','all'):
            dif = metric(k,'kl')-kl
            ci(name+' KL removed match−'+k, dif.mean(1), base, .12 if k=='swap' else 0 if k=='common' else None)
            ci(name+' change '+k+'−match', (metric(k,'change')-change).mean(1),
               threshold=.02 if k=='swap' else None)
            if k == 'swap':
                ci(name+' both directions KL lower', (dif>0).all(1).astype(float), threshold=.50)
                ci(name+' equal norm KL removed match−swap',
                   (metric('normSwap','kl')-metric('normMatch','kl')).mean(1), base)
        ci(name+' actuation Δα B−A', np.diff(metric('none','alpha'), axis=1)[:,0])
        ci(name+' actual KL B−A', np.diff(metric('none','kl'), axis=1)[:,0])
        ci(name+' match over swap CE_Z gain',
           (metric('swap','ceZ')-metric('match','ceZ')).mean(1))
        for k in ('none','match','swap','all'):
            if k != 'none':
                ci(name+' '+k+' motion gain',
                   (metric(k,'weight2')-metric(k,'foreFit')).mean(1), metric(k,'weight2').mean(1))
            for i, field in enumerate(('alpha','kl')):
                val = metric(k,field)
                p = d[('qa','qkl')[i]][:,:,ORDER.index(k)]
                ci(name+' '+k+' forecast gain '+field, ((val**2-(val-p)**2)).mean(1), (val**2).mean(1))
        for j in (0, 1):
            raw = results[:,j,t,:,:,METRICS.index('kl')]
            print('panel', TEST[j], name, 'advantage vs swap',
                  (raw[:,:,2]-raw[:,:,1]).sum()/raw[:,:,0].sum())

def replay(d):
    a = {k: v[0] for k, v in d.items()}
    seed = int(a['seed'])
    fresh = trial(seed, a)
    np.testing.assert_array_equal(fresh['stock'], a['stock'])
    np.testing.assert_array_equal(fresh['w'], a['stock'][:,None,None,:]+a['disp'])
    assert np.max(d['gap']) < 1e-5
    # Independent implementation for matched and swapped releases.
    for i, k in enumerate('NZ'):
        init, _ = restore(seed, data('fork', seed))
        rng = generator(seed+STREAM)
        states = [[deepcopy(init), deepcopy(init)] for j in range(2)]
        for step in range(1, 65):
            x, y = draw(rng)
            zoo.update(init, x, y[k])
            for j in range(2):
                for u in range(2):
                    st = states[j][u]
                    zoo.update(st, x, y[k])
                    base = vector(init)
                    allowed = a['ids'][j,u]
                    base[allowed] = vector(st)[allowed]
                    base[a['o']] = torch.as_tensor((base.double().numpy()+step*a['x'][j]/64)[a['o']]).float()
                    torch.nn.utils.vector_to_parameters(base, st[0].parameters())
        for j in range(2):
            for u in range(2):
                np.testing.assert_array_equal(vector(states[j][u]), fresh['w'][i,j,1+u])
    log('matched and swapped releases, exact replay of both teachers', seed, digest(fresh['w']))


def main(dev):
    seeds = range(PILOT, PILOT+2) if dev else SEEDS
    d = snapshot(seeds)
    direct = design({**data('fork', seeds[0]), **data('pred', seeds[0])})
    for k in direct:
        np.testing.assert_array_equal(direct[k], d[k][0])
    replay(d)
    scores = load('swapscore', seeds)['panel']
    print('cross scores', digest(scores))
    stats(d, scores)
    if not dev:
        if FILE.exists():
            with np.load(FILE) as pack:
                for k in d:
                    np.testing.assert_array_equal(pack[k], d[k])
        else:
            np.savez_compressed(FILE, **d)
        print('specific archive', digest(*d.values()))


def recount():
    with np.load(FILE) as pack:
        d = dict(pack)
    # The archive carries edits and forecast displacements for the panel recount.
    with np.load(ROOT/'primary.npz') as primary:
        first = {k: primary[k][0] for k in ('fork','rg')}
    from base import save
    save('fork', int(d['seed'][0]), **first)
    replay(d)
    out = []
    for i, seed in enumerate(d['seed']):
        row = {k: a[i] for k,a in d.items()}
        result = dict(stock=row['stock'], w=(row['stock'][:,None,None,:]+row['disp']).astype(np.float32))
        out.append([evaluate(row, result, *panel(s)) for s in TEST])
    scores = np.asarray(out)
    print('cross scores', digest(scores))
    stats(d, scores)


if __name__ == '__main__':
    if 'audit' in sys.argv:
        recount()
    else:
        main('dev' in sys.argv)
