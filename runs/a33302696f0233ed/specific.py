"""Can equal-norm, equal-GGN-energy edits on the same 16 entries need different helpers?"""
from copy import deepcopy
import sys

import numpy as np

from archive import fingerprint, load
from arms import GAIN, project
from base import (data, digest, draw, generator, log, restore, RID, ROOT,
                  save, T, vector, zoo)
from field import curvature, sobol
from forecast import adapt, stabilize
from score import center, logits, panel, logpart, rows, softmax
from train import force

NAMES = ('none', 'match', 'swap', 'common', 'grad', 'gram', 'natural', 'all')
WIDTH = 4
STREAM = 3000
TEST = (1725200, 1725201)
METRICS = ('alpha', 'ceZ', 'ceN', 'accZ', 'accN', 'change', 'kl', 'rms2',
           'rescue', 'wrong', 'damage', 'mis', 'joint', 'call', 'weight2',
           'dot', 'fore2', 'numhit', 'foreFit')
FILE = ROOT/'specific.npz'


def common(h, p, x, pool):
    """Optimize the sum over both directions with a shared set of positions."""
    a = h[np.ix_(pool, pool)] + np.diag(1/(GAIN*p[pool]))
    b = h[pool] @ x.T
    used = []
    for _ in range(WIDTH):
        r = a[:, used] @ np.linalg.inv(a[np.ix_(used, used)]) if used else np.empty((len(a), 0))
        resid = b-r @ b[used]
        diag = a.diagonal()-(r*a[:, used]).sum(1)
        improvement = rows(resid, resid)/np.where(diag>0, diag, np.inf)
        improvement[used] = -np.inf
        used.append(improvement.argmax())
    return pool[used]


def design(model):
    o = model['M_O']
    w = model['fork'][0].astype(float)
    g = model['g'].mean(0)
    p = model['p']
    h, k = curvature(w, sobol(1724002, 14))
    k *= (p @ h.diagonal())/(p @ k.diagonal())
    h, _ = stabilize(h, p)
    k, _ = stabilize(k, p)
    assert np.array_equal(model['hdiag'], h.diagonal())
    vals, vecs = np.linalg.eigh(h[np.ix_(o, o)])
    assert vals[-2] > 0
    a, b = (vecs[:, -2:]/np.sqrt(vals[-2:])).T
    if a @ g[o] > 0:
        a = -a
    if b @ g[o] > 0:
        b = -b
    plus, minus = a+b, a-b
    if minus @ g[o] < 0:
        minus = -minus
    # Each unscaled vector has squared H length two.
    scale = min(np.sqrt(.02), np.linalg.norm((model['f_Z'][-1]-model['f_N'][-1])[o])/
                np.linalg.norm(plus))
    x = np.zeros((2, 432))
    x[:, o] = np.stack([plus, minus])*scale
    np.testing.assert_allclose(x @ h @ x.T, np.eye(2)*(2*scale**2), atol=1e-12)
    np.testing.assert_allclose(x[0] @ x[0], x[1] @ x[1], atol=1e-12)
    assert x[0] @ g <= 0 <= x[1] @ g
    pool = np.setdiff1d(RID, o)
    joint = common(h, p, x, pool)
    s = [project(h, p, v, pool, WIDTH) for v in x]
    ids = np.stack([[s[j], s[1-j], joint, model['S_grad'], project(k, p, x[j], pool, WIDTH),
                     model['S_S']] for j in range(2)])
    assert ids.shape == (2, len(NAMES)-2, WIDTH) and not np.isin(o, ids).any()
    y = np.zeros((2, len(NAMES), 432))
    for j, v in enumerate(x):
        path = np.arange(1, T+1)[:, None]*v/T
        for u, free in enumerate((*ids[j], None), 1):
            y[j, u] = adapt(p, h, path, o, free)[-1]
    edits = x[:, None, :]+y
    return dict(o=o, ids=ids, x=x, y=y, angle=vals[-2:], qa=edits @ g,
                qkl=(edits*(edits @ h)).sum(2)*.5,
                shadow=np.stack((model['f_N'][-1], model['f_Z'][-1])))


def plan(seed):
    d = design({**data('pred', seed), **data('fork', seed)})
    save('swapplan', seed, **d)
    log('equal-energy forecast', seed, digest(*d.values()))


def trial(seed, d, fork=None):
    eyes, task = d['o'], d['ids']
    init, _ = restore(seed, data('fork', seed) if fork is None else fork)
    allfree = np.setdiff1d(np.arange(432), eyes)
    out = np.empty((2, 2, len(NAMES), 432), np.float32)
    base = np.empty((2, 432), np.float32)
    gap = np.zeros(2)
    for k, label in enumerate('NZ'):
        rng = generator(seed+STREAM)
        reference = deepcopy(init)
        edited = [[deepcopy(init) for _ in NAMES[1:]] for _ in range(2)]
        for t in range(1, T+1):
            x, y = draw(rng)
            zoo.update(reference, x, y[label])
            base[k] = vector(reference)
            for j in range(2):
                anchor = base[k].astype(float)+(t/T)*d['x'][j]
                out[k, j, 0] = anchor
                for i, (free, st) in enumerate(zip((*task[j], allfree), edited[j]), 1):
                    zoo.update(st, x, y[label])
                    now = anchor.copy()
                    now[free] = vector(st).numpy()[free]
                    force(st, now)
                    out[k, j, i] = vector(st)
                    if t == 1:
                        np.testing.assert_array_equal(out[k, j, i], out[k, j, 0])
                np.testing.assert_array_equal(out[k, j][:, eyes],
                                              np.tile(out[k,j,0,eyes], (len(NAMES), 1)))
            length = np.linalg.norm(out[k, :, 0].astype(float)-base[k], axis=1)
            gap[k] = max(gap[k], abs(length[0]-length[1]))
    return dict(w=out, stock=base, gap=gap)


def train(seed):
    result = trial(seed, data('swapplan', seed))
    save('swaprun', seed, **result)
    log('crossed release', seed, digest(*result.values()))


def equal_norm(arms):
    a, b = arms[1]-arms[0], arms[2]-arms[0]
    m = np.linalg.norm([a, b], axis=1)
    fraction = np.divide(m.min(), m, out=np.zeros_like(m), where=m>0)
    return [arms[0]+u*c for u, c in zip((a, b), fraction)]


def evaluate(d, result, x, yn, yz):
    scores = np.zeros((2, 2, len(NAMES)+2, len(METRICS)))
    rows_ = np.arange(len(x))
    for i, stock in enumerate(result['stock']):
        base = center(logits(stock, x))
        prob = softmax(base, axis=1)
        winner = base.argmax(1)
        logsum = logpart(base)
        guess = d['shadow'][i]
        call0 = logits(guess, x).argmax(1)
        for j in range(2):
            arms = result['w'][i, j].astype(float)
            v = d['x'][j]
            forecast = d['y'][j]
            for k, w in enumerate([*arms, *equal_norm(arms)]):
                z = center(logits(w, x))
                diff = z-base
                delta = logpart(z)-logsum
                dn, dz = diff[rows_, yn], diff[rows_, yz]
                select = z.argmax(1)
                if k == 0:
                    change = select != winner
                    error = change & (winner != yz)
                y = w-arms[0]
                if k < len(arms):
                    pred = forecast[k]
                    call = logits(guess+v+pred, x).argmax(1)
                    both = (call0 == winner) & (call == select) & (winner != select)
                else:
                    pred = np.zeros_like(y)
                    call = call0
                    both = np.zeros(len(x), bool)
                scores[i, j, k] = (
                    (dn-dz).mean(), (delta-dz).mean(), (delta-dn).mean(),
                    (select == yz).mean()-(winner == yz).mean(),
                    (select == yn).mean()-(winner == yn).mean(), (select != winner).mean(),
                    (delta-rows(prob, diff)).mean(), (diff**2).mean(),
                    (change & (select == winner)).mean(), (error & (select == winner)).mean(),
                    change.mean(), error.mean(), both.mean(), (call != call0).mean(),
                    y@y, y@pred, pred@pred, (np.sign(y)*np.sign(pred)>0).sum(),
                    ((pred-y)**2).sum())
    return scores


def score(seed):
    d = data('swapplan', seed)
    result = data('swaprun', seed)
    panels = np.stack([evaluate(d, result, *panel(s)) for s in TEST])
    save('swapscore', seed, panel=panels)
    log('specificity panels', seed, digest(panels))

def freeze(kind):
    print(kind, fingerprint(kind))
    if kind == 'swapplan':
        plans = load(kind)
        print('mean ||x||, max paired error', np.linalg.norm(plans['x'][:,0], axis=1).mean(),
              abs(plans['qkl'][:,0,0]-plans['qkl'][:,1,0]).max())
        print('mean Δα and KL by direction')
        for i, name in enumerate(NAMES):
            print(name, *plans['qa'][:, :, i].mean(0), *plans['qkl'][:, :, i].mean(0))


if __name__ == '__main__':
    name = sys.argv[1]
    if name in ('swapplan', 'swaprun'):
        freeze(name)
    else:
        for seed in range(*map(int, sys.argv[2:])):
            for op in (('plan', 'train', 'score') if name == 'dev' else [name]):
                {'plan': plan, 'train': train, 'score': score}[op](seed)
