"""Paired comparisons. Every saved value is one observation per training start."""
from pathlib import Path
import sys

import numpy as np

from az.field import unpack
from cases import panels
from core import KEY, LAST, ROOT, WIDTH, keys, setup, times


def signhit(a, b):
    return .5+.5*(np.sign(a)*np.sign(b)).mean(-1)


def others(x):
    return (x.sum(0)-x)/(len(x)-1)


def weights(n, w, initial, base, out):
    def add(name, predicted, actual):
        out[name] = signhit(predicted, actual)

    obs = w['Z']-w['N']
    pred = w['fZ']-w['fN']
    for ab in ('NZ', 'NC', 'ZC', 'ND', 'ZD', 'NJ', 'ZH', 'NH', 'UZ', 'UB'):
        a, b = ab
        if a in w and b in w:
            add('e'+ab, w[a]-base, w[b]-base)
    d = WIDTH[n]
    bound = d*(d+1)
    for part, ix in {'in': slice(d), 'recur': slice(d, bound), 'out': slice(bound, None)}.items():
        add('eNZ.'+part, (w['N']-base)[:, ix], (w['Z']-base)[:, ix])
        add('dc.'+part, pred[:, ix], obs[:, ix])
    for j, k in enumerate('NZ'):
        actual = w[k]-base
        add('e'+k, w['f'+k]-base, actual)
        add('e'+k+'.init', initial[:, j], actual)
        add('e'+k+'.other', others(actual), actual)
        add('e'+k+'.wrong', w['f'+('N' if k == 'Z' else 'Z')]-base, actual)
    add('dc', pred, obs)
    add('dc.init', initial[:, 1]-initial[:, 0], obs)
    add('dc.other', others(obs), obs)
    if 'D' in w:
        add('dc.repeat', w['D']-w['N'], obs)
    def norm(x):
        return np.linalg.norm(x, axis=1)
    assert (norm(pred)>0).all() and (norm(obs)>0).all(), 'undefined movement cosine'
    out['dc.cosine'] = (obs*pred).sum(1)/(norm(pred)*norm(obs))
    out['dc.rel'] = norm(pred-obs)/norm(obs)
    ix = np.argsort(abs(pred), axis=1)[:, -pred.shape[1]//4:]
    add('dc.q4', np.take_along_axis(pred, ix, 1), np.take_along_axis(obs, ix, 1))


def forward(p, x):
    n = x.shape[1]
    a, r, o = unpack(p, WIDTH[n], n)
    if n == 3:
        h = np.zeros((len(a), len(x)))
        for u in x.T:
            h = np.maximum(r @ h + a[:, None]*u, 0)
        return (o @ h).T
    h = np.zeros((len(x), len(a)))
    for u in x.T:
        h = np.maximum(h @ r.T + u[:, None]*a, 0)
    return h @ o.T


def measure(p, panel):
    x, y, tests = panel
    z = forward(p, x)
    i = np.arange(len(x))
    result = {}
    c = z.argmax(1)
    top = z[i, c]
    logz = top+np.log(np.exp(z-top[:, None]).sum(1))
    for k in 'NZCHI':
        if k in y:
            result['a'+k] = (c == y[k]).mean()
            result['ce'+k] = (logz-z[i, y[k]]).mean()
    result['tie'] = ((z == top[:, None]).sum(1)>1).mean()
    result['first'] = (c == x.argmax(1)).mean()
    result['third'] = result['aZ']+result['aC']-result['first']
    sign = np.sign(z[i, y['N']]-z[i, y['Z']]).astype(np.int8)
    raw = {'p': sign, 'c': c.astype(np.int8)}
    result['p'] = sign.mean()
    result['ptie'] = (sign == 0).mean()
    for k, (xx, a, b) in tests.items():
        z = forward(p, xx)
        gap = (z[i, a]-z[i, b]).reshape(4, -1)
        signed = np.sign(gap)
        hits = signed.sum(0)
        result[k] = hits.mean()/4
        result[k+'.raw'] = gap.mean()
        result[k+'.norm'] = gap.mean()/max(abs(gap).mean(), 1e-15)
        result[k+'.zero'] = (gap == 0).mean()
        result[k+'.plus'] = (hits == 4).mean()
        result[k+'.minus'] = (hits == -4).mean()
        strict = (z == z.max(1)[:, None]).sum(1) == 1
        pred = z.argmax(1)
        result[k+'.allplus'] = (strict & (pred == a)).reshape(4, -1).all(0).mean()
        result[k+'.allminus'] = (strict & (pred == b)).reshape(4, -1).all(0).mean()
        raw[k] = np.sign(hits).astype(np.int8)
    return result, raw


def batch(w, panel, k, out):
    stats, raw = zip(*(measure(p, panel) for p in w))
    for m in stats[0]:
        out[k+'.'+m] = np.array([s[m] for s in stats])
    return {m: np.stack([r[m] for r in raw]) for m in raw[0]}


def decisions(out, raw, y):
    c = {k: d['c'] for k, d in raw.items()}
    bad = c['N'] != y['N']
    for a, b in ('NZ', 'NC', 'NJ', 'ND', 'ZH', 'NH', 'ZC', 'ZD', 'UN', 'UB', 'UZ'):
        if a in c and b in c:
            same = c[a] == c[b]
            out['same'+a+b] = same.mean(1)
            if a == 'N':
                out['err'+a+b] = (same & bad).sum(1)/bad.sum(1)
    if 'fN' not in c:
        return
    out['sameF'] = (c['fN'] == c['fZ']).mean(1)
    for m in ('p','q'):
        actual = (raw['N'][m]>0) & (raw['Z'][m]<0)
        flag = (raw['fN'][m]>0) & (raw['fZ'][m]<0)
        out[m+'.base'] = actual.mean(1)
        out[m+'.flag'] = flag.mean(1)
        out[m+'.match'] = (actual & flag).mean(1)
        out[m+'.mismatch'] = (others(actual)*flag).mean(1)
    for k, j in ('NZ', 'ZN'):
        out[k+'.pred.c'] = (c['f'+k] == c[k]).mean(1)
        failed = c[k] != y[k]
        out[k+'.pred.err'] = ((c['f'+k] == c[k]) & failed).sum(1)/failed.sum(1)
        for m in ('p', 'q'):
            actual = raw[k][m]
            prefix = k+'.'+m+'.'
            out[prefix+'F'] = signhit(raw['f'+k][m], actual)
            out[prefix+'flip'] = signhit(raw['f'+j][m], actual)
            out[prefix+'teacher'] = signhit(1 if k == 'N' else -1, actual)
            out[prefix+'init'] = signhit(raw['I'][m][:, :actual.shape[1]], actual)
            other = others(actual)
            out[prefix+'loo'] = signhit(other, actual)
            out[prefix+'pair'] = .5*(raw['f'+k][m]*(actual-other)).mean(1)
            if k == 'Z' and 'D' in raw:
                out[prefix+'repeat'] = signhit(raw['D'][m], actual)


def evaluate(n, root, offset, count=None):
    with np.load(root/f'actual{n}.npz') as z:
        act = z['w'][:count].astype(float)
    with np.load(root/f'future{n}.npz') as z:
        forecast, initial = z['w'][:len(act)], z['initial'][:len(act)]
    rows = {}
    small, large = (panels(n, size, offset) for size in (4096, 16384))
    init = batch(act[:, 0], large, 'I', rows) if not offset else None
    for j, t in enumerate(times(n)):
        if offset and t not in (512, LAST[n]):
            continue
        w = {a: act[:, i] for i, (a, u) in enumerate(keys(n)) if u == t}
        out = {}
        big = t in KEY or t == LAST[n]
        panel = large if big else small
        if not offset:
            w.update(fN=forecast[:, 0, j], fZ=forecast[:, 1, j])
            weights(n, w, initial, act[:, 0], out)
        else:
            w = {k: v for k, v in w.items() if k in 'NZCH'}
        raw = {a: batch(p, panel, a, out) for a, p in w.items()}
        if not offset:
            raw['I'] = init
        decisions(out, raw, panel[1])
        assert all(np.isfinite(v).all() for v in out.values())
        rows.update({f'{t}.{k}': v for k, v in out.items()})
    return rows


if __name__ == '__main__':
    setup()
    root = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    for n in WIDTH:
        for offset in (0, 20):
            data = evaluate(n, root, offset)
            np.savez_compressed(root/f'scores{n}_{offset}.npz', **data)
            print('scored', n, offset, len(data), flush=True)
